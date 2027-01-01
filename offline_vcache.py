"""Offline vCache. Run with the vcache Poetry interpreter, see --help."""

import os, sys, json, shutil, time, subprocess, fcntl
from pathlib import Path

REPLAY0 = os.getenv("TM3_REPLAY_FLOOR0") == "1"
REF = Path("/root/tm3_replay")
HERE = Path(__file__).resolve().parent
ROOT = Path("/root/autodl-tmp")
PAPER = Path("/root/Multi-Turn-Semantic-Caching")
VC = HERE.parents[1] / "vcahce"
FULL_PROMPT = os.getenv("OFFLINE_VCACHE_FULL_PROMPT") == "1"
DEFAULT_OUT = ROOT / ("离线vCache_完整Prompt_容量all" if FULL_PROMPT else "离线vCache_冻结缓存_全模型")
OUT = Path(os.getenv("OFFLINE_VCACHE_OUTPUT", DEFAULT_OUT))
if FULL_PROMPT and OUT.resolve() == (ROOT / "离线vCache_冻结缓存_全模型").resolve():
    raise ValueError("完整 prompt 需要独立的输出目录")
if REPLAY0 and (not FULL_PROMPT or "Floor0" not in OUT.name):
    raise ValueError("Use a separate Floor0 output and full prompts")
TM = PAPER / "tm3_all_2844_398_1960/pairwise"
CL = ROOT / "SemBenchmarkClassification/3k600"
LARGE = ROOT / "tm3_large_balanced"
STOP = ROOT / "TM3_PointerSTOP"
BGE = ROOT / "models/bge-base-en-v1.5"
BART = ROOT / "models/distilbart-cnn-12-6"
SPLITS = ("train", "validation", "test")


def path_for(ds, s):
    if ds == "Classification":
        return CL / "split_train3000_val600_seed42" / f"{s}.parquet"
    src = (
        LARGE / "data/pairwise/closed_input"
        if ds == "TM3/大样本" and s != "test"
        else TM / "input"
    )
    return src / f"{s}.parquet"


def write(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(p)


def inventory():
    jobs = []
    for ds in ("TM3/小样本",):
        jobs.append(dict(dataset=ds, name="原版vCache_BGE", kind="base", source=None))
    roots = [
        TM / "runs",
        ROOT / "tm3-question/data/pairwise/runs",
        STOP,
    ]
    for root in roots:
        for p in sorted(root.rglob("best*.ckpt")):
            if p.name not in ("best.ckpt", "best_validation_reward.ckpt"):
                continue
            rel = str(p.relative_to(root))
            if any(
                x in rel
                for x in (
                    "eval_",
                    "preflight",
                    "smoke",
                    "generator_forced_",
                    "Joint_语义约束",
                )
            ):
                continue
            ds = (
                "TM3/大样本"
                if root == LARGE
                else "Classification"
                if root == CL
                else "TM3/小样本"
            )
            kind = (
                "generator"
                if p.parent.name == "generator"
                else "joint"
                if p.parent.name == "joint"
                else "selector"
            )
            if kind != "selector":
                continue
            stage = "SFT" if p.name.startswith("best_validation") else "RL"
            token = "token_pipeline" in rel or root == STOP
            question = (
                token or "tm3-question" in root.parts or rel.startswith("question/")
            )
            lo, hi = 2, 4
            if "k2_6" in rel or "forced_k6" in rel:
                hi = 6
            if "k1_2" in rel:
                lo, hi = 1, 2
            if "k4_6" in rel:
                lo, hi = 4, 6
            if kind != "selector":
                name = kind.title() + (
                    "_语义约束" if root.name == "tm3_small_semantic" else ""
                )
            elif root == CL:
                name = (
                    (p.parts[-3] if "abc_batch1" in rel else f"K{lo}-{hi}")
                    + "_"
                    + stage
                )
            elif root == LARGE:
                name = rel.split("/")[0] + "_" + stage
            else:
                eta = rel.split("eta")[-1].split("_")[0].split("/")[0]
                name = (
                    ("PointerSTOP" if root == STOP else "逐Token" if token else "分段")
                    + ("_强制问题词" if question else "")
                    + f"_eta{eta}_K{lo}-{hi}_"
                    + stage
                )
            if "kl0.02" in rel.lower():
                name += "_KL0.02"
            jobs.append(
                dict(
                    dataset=ds,
                    name=name,
                    kind=kind,
                    token=token,
                    question=question,
                    lo=lo,
                    hi=hi,
                    source=str(p),
                )
            )
    assert len(set((j["dataset"], j["name"]) for j in jobs)) == len(jobs)
    # Preserve existing snapshots, even when training has advanced.
    for j in jobs:
        dest = OUT / j["dataset"] / j["name"]
        dest.mkdir(exist_ok=True, parents=True)
        if j["source"]:
            p = Path(j["source"])
            dst = dest / "模型.ckpt"
            if not dst.exists():
                tmp = dst.with_suffix(".partial")
                with p.open("rb") as f, tmp.open("wb") as target:
                    st = os.fstat(f.fileno())
                    shutil.copyfileobj(f, target, 8 << 20)
                    assert (
                        st.st_mtime_ns == os.fstat(f.fileno()).st_mtime_ns
                        and st.st_size == target.tell()
                    )
                tmp.chmod(0o444)
                tmp.replace(dst)
        write(dest / "配置.json", j)
        print(j["dataset"], j["name"], flush=True)
    write(OUT / "模型清单.json", jobs)


def dataset(ds):
    import pandas as pd

    parts = []
    for split in SPLITS:
        cols = (
            ["prompt", "ID_Set", "response_llama_3_70b_lat"]
            if ds == "Classification"
            else ["state_id", "prompt", "answer", "conversation_id", "turn_idx"]
        )
        t = pd.read_parquet(path_for(ds, split), columns=cols)
        t["part"] = split
        if ds == "Classification":
            t["state_id"] = [f"{split}-{i}" for i in range(len(t))]
            t["conversation_id"] = t.state_id
            t["turn_idx"] = 0
        parts.append(t)
    f = pd.concat(parts, ignore_index=True)
    assert (
        f.state_id.is_unique and f.groupby("conversation_id").part.nunique().max() == 1
    )
    assert f.prompt.notna().all()
    return f


def save_array(file, arr):
    import numpy as np

    assert np.isfinite(arr).all()
    tmp = file.with_suffix(".partial")
    with open(tmp, "wb") as fp:
        np.save(fp, arr)
    tmp.replace(file)


def context(ds):
    import numpy as np, pandas as pd

    sys.path.insert(0, str(PAPER))
    import data

    f = dataset(ds)
    path = OUT / ds / "上下文.npy"
    if path.exists():
        return
    if REPLAY0:
        src = REF / "taskmaster3"
        for split in SPLITS:
            ref = pd.read_parquet(src / "input" / (split + ".parquet"))
            local = f[f.part == split]
            for col in ("state_id", "conversation_id", "turn_idx"):
                assert np.array_equal(local[col].to_numpy(), ref[col].to_numpy()), col
        e = np.load(src / "上下文.npy")
        assert e.shape == (len(f), 768) and np.isfinite(e).all()
        save_array(path, e)
        return
    if ds == "TM3/小样本" and not FULL_PROMPT:
        with np.load(
            ROOT / "tm3_paper_compare_2844/data/taskmaster3/embeddings.npz"
        ) as z:
            assert np.array_equal(z["state_ids"], f.state_id.to_numpy())
            save_array(path, data.l2_normalize(z["context"]))
            return
    if FULL_PROMPT or ds == "Classification":
        texts = f.prompt.tolist()
    else:
        src = pd.read_parquet(
            ROOT / "Multi-Turn-Semantic-Caching/data/data/taskmaster3/states.parquet"
        )
        mapping = {}
        for _, g in src.groupby("conversation_id", sort=False):
            history = []
            for r in g.sort_values("turn_idx").itertuples():
                mapping[r.state_id] = data.context_string(history, r.query)
                history.append((r.query, r.reference_answer))
        texts = [mapping[k] for k in f.state_id]
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "local_bge", VC / "vcache/vcache_core/splitter/embedding_model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    encoder = module.EmbeddingModel(model_name=str(BGE), device="cuda")
    arrays = []
    for i in range(0, len(texts), 32):
        if i % 1024 == 0:
            print("上下文", i, len(texts))
        arrays.append(encoder.get_embeddings_tensor(texts[i : i + 32]).cpu().numpy())
    save_array(path, data.l2_normalize(np.vstack(arrays)))


def batch_embeddings(engine, j, prompts):
    """Same greedy keyword policy as pair_replay, with padding for batched inference."""
    import torch
    from benchmarks.benchmark_ucloud import forced_question_candidates

    with torch.inference_mode():
        if j["kind"] == "generator":
            rows, _ = engine._generator.generate(prompts, sample=False)
            text = [
                engine._join_selected_keywords(row.keywords) or p
                for row, p in zip(rows, prompts)
            ]
            return engine._encode(text).cpu().numpy()
        if engine._distinct_words or engine._history_only_with_api_question_keywords:
            raise ValueError("Unexpected selector settings")
        force = j["question"]
        if j["token"]:
            vec, mask, required = engine.token_encoder.encode_prompts(prompts)
            nonempty = list(range(len(prompts)))
        else:

            def segment(p):
                terms = engine._segment_prompt(
                    p,
                    granularity="word",
                    word_tokenizer=engine._word_tokenizer,
                    keep_section=False,
                    remove_stopwords=engine._remove_stopwords,
                    **(
                        {"forced_section": True}
                        if force and engine._filter_profile != "standard"
                        else {}
                    ),
                )
                return [
                    s.strip()
                    for s in terms
                    if s.strip()
                    and (
                        not engine._remove_stopwords
                        or s.strip() not in engine._selector_stopwords
                    )
                ]

            candidates = [
                forced_question_candidates(p, segment) if force else (segment(p), None)
                for p in prompts
            ]
            nonempty = [i for i, (words, _) in enumerate(candidates) if words]
            terms = [s for i in nonempty for s in candidates[i][0]]
            if terms:
                lengths = [len(candidates[i][0]) for i in nonempty]
                parts = torch.cat(
                    [
                        engine._encode_candidates(terms[k : k + 128])
                        for k in range(0, len(terms), 128)
                    ]
                )
                vec = torch.nn.utils.rnn.pad_sequence(
                    parts.split(lengths), batch_first=True
                )
                mask = (
                    torch.arange(vec.shape[1], device=vec.device)[None, :]
                    < torch.tensor(lengths, device=vec.device)[:, None]
                )
                required = None
                if force:
                    required = torch.nn.utils.rnn.pad_sequence(
                        [
                            torch.tensor(candidates[i][1], dtype=torch.bool)
                            for i in nonempty
                        ],
                        batch_first=True,
                    ).to(vec.device)
        text = [""] * len(prompts)
        if nonempty:
            sel = engine._policy.select(
                vec,
                mask,
                engine._max_k,
                True,
                min_k=engine._min_k,
                required_mask=required,
                require_one_from_mask=force,
                strict_question_budget=force,
            )
            if force:
                assert (
                    (required.gather(1, sel.indices) & sel.selected_mask).any(1)
                    | ~required.any(1)
                ).all()
            for i, inds, keep in zip(
                nonempty, sel.indices.tolist(), sel.selected_mask.tolist()
            ):
                chosen = sorted({k for k, m in zip(inds, keep) if m})
                if j["token"]:
                    text[i] = engine.token_encoder.render(prompts[i], chosen, " ")
                else:
                    text[i] = engine._join_selected_keywords(
                        [candidates[i][0][k] for k in chosen] or candidates[i][0][:1]
                    )
        if j["kind"] == "joint":
            summaries, _ = engine._summary_policy(prompts, sample=False)
            text = [engine._combine_key(t, s) for t, s in zip(text, summaries)]
        return engine._encode([t or p for t, p in zip(text, prompts)]).cpu().numpy()


def features(j):
    import numpy as np

    ds = j["dataset"]
    out = OUT / ds / j["name"]
    path = out / "重排向量.npy"
    if path.exists():
        return
    from pair_replay import build_engine
    from benchmarks import benchmark_ucloud as ucloud

    os.environ.update(
        PAIR_TOKEN_REPLAY=str(int(j["token"])),
        KEY_SELECTOR_STRICT_QUESTION_BUDGET=str(int(j["question"])),
    )
    sys.argv = [
        "offline",
        "--dataset",
        str(path_for(ds, "test")),
        "--embedding-model-path",
        str(BGE),
        "--device",
        "cuda",
        "--seed",
        "42",
        "--selector-space-concat-keywords",
        "--selector-similarity-mode",
        "concatenated_cosine",
        "--output-dir",
        str(out),
    ]
    if j["kind"] == "generator":
        sys.argv += [
            "--key-generator-checkpoint",
            str(out / "模型.ckpt"),
            "--key-generator-model",
            str(BART),
            "--key-generator-max-new-tokens",
            "32",
        ]
    else:
        sys.argv += [
            "--key-selector-checkpoint",
            str(out / "模型.ckpt"),
            "--key-selector-min-k",
            str(j["lo"]),
            "--key-selector-max-k",
            str(j["hi"]),
            "--selector-filter-profile",
            "classification",
            "--selector-word-tokenizer",
            "spacy-noun-chunks",
        ]
        if j["question"]:
            sys.argv.append("--selector-require-question-keyword")
    args = ucloud._parse_args()
    engine = build_engine(j["kind"], args)
    f = dataset(ds)
    batches = []
    step = 8 if j["kind"] in ("generator", "joint") else 16
    sample = f.prompt.iloc[:4].tolist()
    batch = batch_embeddings(engine, j, sample)
    single = np.asarray([engine.get_selected_embedding(p) for p in sample])
    similarity = (batch * single).sum(1)
    print("单条与批量推理余弦核对", similarity)
    use_batch = bool((similarity > 0.9999).all())
    for i in range(0, len(f), 256):
        block = out / f"分块_{i}.npy"
        if not block.exists():
            ps = f.prompt.iloc[i : i + 256].tolist()
            if use_batch:
                vectors = np.vstack(
                    [
                        batch_embeddings(engine, j, ps[k : k + step])
                        for k in range(0, len(ps), step)
                    ]
                )
            else:
                vectors = [engine.get_selected_embedding(p) for p in ps]
            save_array(block, np.asarray(vectors, dtype=np.float32))
        batches.append(np.load(block))
        print("模型编码", i + len(batches[-1]), "/", len(f))
    x = np.vstack(batches)
    save_array(path, x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12))
    for b in out.glob("分块_*.npy"):
        b.unlink()


def queue(stage, worker, total):
    jobs = json.loads((OUT / "模型清单.json").read_text())
    jobs.sort(
        key=lambda j: (
            j["kind"] != "base",
            "SFT" in j["name"],
            j["dataset"] == "Classification",
        )
    )
    extra = os.getenv("POINTER_RL_ONLY") == "1"
    jobs = [
        j
        for j in jobs
        if REPLAY0 or (j["name"].startswith("PointerSTOP") and "_RL" in j["name"]) == extra
    ]
    jobs = jobs[worker::total]
    failures = []
    for j in jobs:
        out = OUT / j["dataset"] / j["name"]
        if (out / "测试结果.json").exists():
            continue
        if stage == "encode" and (not j["source"] or (out / "重排向量.npy").exists()):
            continue
        label = "编码" if stage == "encode" else "评测"
        print(time.ctime(), label, out, flush=True)
        if stage == "score":
            while not (OUT / j["dataset"] / "上下文.npy").exists() or (
                j["source"] and not (out / "重排向量.npy").exists()
            ):
                if (out / "编码失败").exists():
                    break
                time.sleep(10)
            if (out / "编码失败").exists():
                failures.append(j["name"])
                continue
        marker = out / (label + "失败")
        marker.unlink(missing_ok=True)
        with (out / (label + ".log")).open("a") as f:
            for attempt in range(3):
                rc = subprocess.call(
                    [
                        sys.executable,
                        "-u",
                        __file__,
                        "one",
                        stage,
                        str(out / "配置.json"),
                    ],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
                if rc == 0:
                    break
                print("retry", attempt + 1, flush=True)
                time.sleep(20)
            if rc:
                failures.append(j["name"])
                marker.touch()
    print("失败列表", failures)
    if failures:
        sys.exit(1)


def score(j, budget="all"):
    import numpy as np, pandas as pd
    from types import SimpleNamespace

    sys.path.insert(0, str(PAPER))
    import data, offline

    if REPLAY0:
        offline.VC_FLOOR = 0.0
        print("VC_FLOOR", offline.VC_FLOOR, "full prompt, same conversation allowed")
    assert Path(offline.__file__).resolve() == PAPER / "offline.py"
    ds = j["dataset"]
    out = OUT / ds / j["name"]
    f = dataset(ds)
    cal, val, test = [np.flatnonzero(f.part == s) for s in SPLITS]
    src = np.r_[cal, val]
    ids = f.state_id.to_numpy()
    print(ds, j["name"], "训练、验证、测试", len(cal), len(val), len(test))
    w = SimpleNamespace(
        conv_code=pd.factorize(f.conversation_id)[0], pos_in_conv=f.turn_idx.to_numpy()
    )
    if ds == "Classification":
        raw = f.response_llama_3_70b_lat.to_numpy(float)
        classes = f.ID_Set.to_numpy(int)
        assert (classes >= 0).all()
    else:
        source = (
            pd.read_parquet(
                ROOT
                / "Multi-Turn-Semantic-Caching/data/data/taskmaster3/states.parquet"
            )
            .set_index("state_id")
            .loc[ids]
        )
        assert np.array_equal(source.reference_answer.to_numpy(), f.answer.to_numpy())
        assert (source.split.iloc[test] == "test").all() and not (
            source.split.iloc[src] == "test"
        ).any()
        raw = (
            source[["history_tokens", "query_tokens", "answer_tokens"]]
            .sum(axis=1)
            .to_numpy(float)
        )
        from tm3_online import OnlineJudge

        states = {
            r.state_id: dict(prompt=r.prompt, response=r.answer) for r in f.itertuples()
        }
        judge = OnlineJudge(states, TM / "input/test.parquet", "missing")
        known = {}
        if REPLAY0:
            costs = np.concatenate([pd.read_parquet(REF / "taskmaster3/input" / (s + ".parquet")).cost.to_numpy() for s in SPLITS])
            assert np.array_equal(raw, costs)
            with (REF / "labels.jsonl").open() as stream:
                for line in stream:
                    a, b, v = json.loads(line)
                    known[a,b] = v
        for split in SPLITS[:2]:
            p = path_for(ds, split).with_name(split + "_pairs.jsonl")
            if not p.exists():
                continue
            for line in p.open():
                r = json.loads(line)
                if r["acceptable"] is None:
                    continue
                a, b = r["target_state_id"], r["candidate_state_id"]
                known[a, b] = int(r["acceptable"])
                if r.get("symmetric"):
                    known[b, a] = known[a, b]
    lo, hi = np.quantile(raw[cal], data.COST_QUANTILES)
    w.cost = np.clip((raw - lo) / max(hi - lo, 1e-12), 0, 1)
    assert (
        np.isfinite(w.cost).all() and w.cost[val].sum() > 0 and w.cost[test].sum() > 0
    )
    phase = "训练回放"

    class Labels:
        def lookup(self, t, c):
            t = np.asarray(t, dtype=int)
            c = np.asarray(c, dtype=int)
            if len(c):
                assert c.max() < (test[0] if phase in ["测试", "验证回放"] else val[0])
                assert (t < test[0]).all() if phase != "测试" else (t >= test[0]).all()
            if ds == "Classification":
                return (classes[t] == classes[c]).astype(float)
            result = []
            for i, k in zip(t, c):
                key = (ids[i], ids[k])
                if key not in known:
                    known[key] = int(judge.judge(*key))
                    with (out / "缺失判定.jsonl").open("a") as log:
                        print(
                            json.dumps([phase, *key, known[key]], ensure_ascii=False),
                            file=log,
                        )
                    if len(known) % 25 == 0:
                        print(phase, dict(judge.stats))
                result.append(known[key])
            return np.asarray(result, float)

    w.labels = Labels()
    E = np.load(OUT / ds / "上下文.npy")
    assert len(E) == len(f)

    class Rerank(offline.VCache):
        def nearest(self, idx):
            if not self.n:
                return super().nearest(idx)
            # Keep paper conversation exclusion, change only ranking and similarity.
            coarse = E[idx] @ self.emb[: self.n].T
            if not REPLAY0:
                coarse[w.conv_code[idx, None] == self.conv[None, : self.n]] = -np.inf
            k = min(30, self.n)
            top = np.argsort(-coarse, axis=1, kind="stable")[:, :k]
            sim = np.empty((len(idx), k), float)
            for i, cols in enumerate(top):
                sim[i] = ref[self.ent[cols]] @ ref[idx[i]]
            ix = np.arange(len(idx))
            sim[~np.isfinite(coarse[ix[:, None], top])] = -np.inf
            best = sim.argmax(1)
            good = np.isfinite(sim[ix, best])
            return np.where(good, top[ix, best], -1), np.where(
                good, np.round(sim[ix, best], 3), 0.0
            )

    if j["source"]:
        ref = np.load(out / "重排向量.npy")
        assert len(ref) == len(f)
    class Base(offline.VCache):
        def nearest(self, idx):
            if not self.n:
                return super().nearest(idx)
            scores = self.E[idx] @ self.emb[:self.n].T
            best = scores.argmax(axis=1)
            return best, np.round(scores[np.arange(len(idx)),best].astype(float),3)
    cls = Rerank if j["source"] else (Base if REPLAY0 else offline.VCache)
    vc = cls(w, E, budget, len(src))
    u = np.random.default_rng(data.SEED + 51).random(len(f))

    def replay(indices, seed):
        order = offline.replay_order(w, indices, seed)
        for i in range(0, len(order), offline.VC_BATCH * 10):
            vc.replay(order[i : i + offline.VC_BATCH * 10])
            print(
                phase,
                min(i + offline.VC_BATCH * 10, len(order)),
                len(order),
                "缓存条数",
                vc.n,
            )

    def decide(idx, cand, alpha, delta):
        hits = np.isfinite(alpha) & (
            u[idx] > offline.vc_tau(np.nan_to_num(alpha), delta)
        )
        return offline.Decisions(w, idx, cand, hits, vc.n)

    def metrics(d, delta):
        s = d.summary()
        h, b = int(s["hits"]), int(s["rejected"])
        assert s["unjudged"] == 0
        return dict(
            dataset=ds,
            model=j["name"],
            budget=budget,
            delta=delta,
            entries=int(d.entries),
            queries=len(d.idx),
            hits=h,
            correct=h - b,
            wrong=b,
            hit_pct=100 * h / len(d.idx),
            precision_pct=100 * (h - b) / h if h else None,
            relative_loss=float(d.losses().sum() / d.cost.sum()),
        )

    replay(cal, data.SEED + 51)
    phase = "验证选参"
    cv, av, _ = vc.frozen(val)
    sweep = [(d, decide(val, cv, av, d)) for d in offline.VC_DELTAS]
    delta, _, _ = offline.select(sweep, w.cost[val].sum())
    pd.DataFrame([metrics(dec, d) for d, dec in sweep]).to_csv(
        out / "验证集选参.csv", index=False
    )
    print("验证集选出 delta", delta)
    phase = "验证回放"
    replay(val, data.SEED + 52)
    phase = "测试"
    before = (vc.n, vc.clock, vc.ent.tobytes(), repr(vc.obs))
    assert np.isin(vc.ent[: vc.n], src).all()
    pd.DataFrame(
        dict(
            state_id=ids[vc.ent[: vc.n]], observations=[len(o) for o in vc.obs[: vc.n]]
        )
    ).to_csv(out / "冻结缓存.csv", index=False)
    ct, at, _ = vc.frozen(test)
    d = decide(test, ct, at, delta)
    assert (vc.n, vc.clock, vc.ent.tobytes(), repr(vc.obs)) == before and np.isin(
        ct[d.reuse], src
    ).all()
    result = metrics(d, delta)
    pd.DataFrame(
        dict(
            state_id=ids[test],
            candidate=np.where(ct >= 0, ids[ct], ""),
            alpha=at,
            hit=d.reuse,
            correct=d.accepted,
        )
    ).to_csv(out / "测试明细.csv", index=False)
    print("测试完成", result)
    write(out / "测试结果.json", result)
    with (OUT / ".汇总锁").open("w") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        df = pd.DataFrame(
            [json.loads(p.read_text()) for p in OUT.rglob("测试结果.json")]
        ).sort_values(["dataset", "model"])
        df.to_csv(OUT / "全部测试结果.csv", index=False)
        for dataset_name, g in df.groupby("dataset"):
            g.to_csv(OUT / dataset_name / "测试汇总.csv", index=False)
            lines = [
                f"# {dataset_name} 离线 vCache",
                "",
                "| 模型 | δ | 缓存条数 | 请求数 | 命中率 | Precision | 正确 | 错误 | 相对损失 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for a in g.itertuples():
                prec = "—" if pd.isna(a.precision_pct) else f"{a.precision_pct:.2f}%"
                lines.append(
                    f"|{a.model}|{a.delta}|{a.entries}|{a.queries}|{a.hit_pct:.4f}%|{prec}|{a.correct}|{a.wrong}|{a.relative_loss:.6f}|"
                )
            (OUT / dataset_name / "测试汇总.md").write_text("\n".join(lines) + "\n")


def pointer_queue():
    """Wait for newly trained Pointer STOP runs without mixing them into active shards."""
    while True:
        inventory()
        items = json.loads((OUT / "模型清单.json").read_text())
        active = [
            j
            for j in items
            if j["name"].startswith("PointerSTOP") and "_RL" in j["name"]
        ]
        print("已固定 Pointer STOP RL 权重", len(active), "/ 4")
        if len(active) >= 4:
            break
        time.sleep(120)
    os.environ["POINTER_RL_ONLY"] = "1"
    queue("encode", 0, 1)
    queue("score", 0, 1)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["prepare", "encode", "score", "one", "pointer"]
    )
    parser.add_argument("args", nargs="*")
    a = parser.parse_args()
    if a.stage == "prepare":
        inventory()
        for ds in ("TM3/小样本",):
            if not (OUT / ds / "上下文.npy").exists():
                subprocess.run(
                    [sys.executable, "-u", __file__, "one", "context", ds], check=True
                )
    elif a.stage == "one":
        mode, p = a.args
        if mode == "context":
            return context(p)
        j = json.loads(Path(p).read_text())
        if j["kind"] not in ("base","selector") or j["dataset"] != "TM3/小样本":
            raise SystemExit("Only TM3 selectors and baselines enabled")
        if mode == "encode":
            return features(j)
        if mode != "score":
            raise ValueError(mode)
        score(j)
    elif a.stage == "pointer":
        pointer_queue()
    else:
        queue(a.stage, *map(int, a.args or [0, 1]))


if __name__ == "__main__":
    main()
