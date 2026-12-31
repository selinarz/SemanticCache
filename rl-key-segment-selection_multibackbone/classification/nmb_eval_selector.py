"""TM3 评测。python nmb_eval_selector.py B 或 python nmb_eval_selector.py all。
加 --check 只核对路径和配置，不调用 Judge。默认按下方 GROUPS 运行。
"""
import argparse
import json
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

GROUPS = ["B"]  # 可改为 ["A", "B", "C", "generator", "joint"]
ROOT = Path("/root/autodl-tmp")
TM3 = Path("/root/Multi-Turn-Semantic-Caching/tm3_all_2844_398_1960/pairwise")
DATASET = TM3 / "input/test.parquet"
OUTPUT_ROOT = ROOT / "nmb_eval_selector"
BGE = ROOT / "models/bge-base-en-v1.5"
BART = ROOT / "models/distilbart-cnn-12-6"
JUDGE_CONFIG = Path("/root/config.json")
RUN = TM3 / "runs/concatenated_cosine_eta0.003_balanced_bce/token_pipeline/forced_k4"
RUN_C = TM3 / "runs/concatenated_cosine_eta0.0003_balanced_bce/token_pipeline/forced_k4"
# 模型类型、best 权重、逐 Token、强制问题关键词
PRESETS = {
    "A": ("selector", RUN / "rl/best.ckpt", True, True),
    "B": ("selector", RUN / "rl_kl0.02/best.ckpt", True, True),
    "C": ("selector", RUN_C / "rl_kl0.02/best.ckpt", True, True),
    "generator": ("generator", ROOT / "tm3_small_semantic/generator/best.ckpt", False, False),
    "joint": ("joint", ROOT / "tm3_small_semantic/joint/best.ckpt", False, False),
}
MAX_NEW_TOKENS = 32
OBSERVATIONS = [3]  # 例如 [4, 6]
DELTAS = [0.098]     # 例如 [0.03, 0.05, 0.08]，与上面列表全组合

PAIRS = []          # 只跑指定组合时填写 [(4, 0.08), (6, 0.05)]，优先于两个列表
MIN_K, MAX_K = 2,4
TOP_K = 30
GPU = int(os.getenv("PAIR_GPU", "0"))
MAX_SAMPLES = None  # None 跑全部，填 100 可先试跑
JUDGE = "missing"   # TM3：missing 缺标时调用付费 Judge，off 只查本地标签

JUDGE_API_LIMIT = 1000000  # 每次回放最多的新 Judge 请求数，TM3_API_LIMIT 环境变量可覆盖
MAX_RETRIES = 3 # 每组首次失败后最多重跑几次
RETRY_DELAY_SECONDS = 10

JUDGE_RETRIES = 5  # 同一请求失败后最多再试几次，0 关闭重试

HERE = Path(__file__).resolve().parent
VCACHE = HERE.parents[1] / "vcahce"
PYTHON = VCACHE / ".venv/bin/python"

def evaluate(group, check):
    MODEL, checkpoint, token_replay, REQUIRE_QUESTION = PRESETS[group]
    OUTPUT = OUTPUT_ROOT / group
    if MAX_SAMPLES is not None:
        OUTPUT = OUTPUT / f"sample_{MAX_SAMPLES}"
    print(group, checkpoint, "token_replay=", token_replay, "require_question=", REQUIRE_QUESTION, flush=True)
    grid = list(dict.fromkeys(PAIRS or itertools.product(OBSERVATIONS, DELTAS)))
    if not grid or any(not isinstance(ob, int) or ob < 1 or not 0 < delta < 1 for ob, delta in grid):
        raise ValueError("请提供正整数 OB 和 0 到 1 之间的 delta")
    if TOP_K < 1 or (MAX_SAMPLES is not None and MAX_SAMPLES < 1):
        raise ValueError("检查 TOP_K 和 MAX_SAMPLES")
    for path in [checkpoint, DATASET, PYTHON, BGE / "config.json", HERE / "pair_replay.py"]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if MODEL in ("generator","joint") and not (BART / "config.json").is_file():
        raise FileNotFoundError(BART)
    if not 1 <= MIN_K <= MAX_K or MAX_NEW_TOKENS < 1:
        raise ValueError("检查 K 或生成长度")
    if check:
        print(DATASET, grid, OUTPUT)
        return
    output = OUTPUT.resolve()
    output.mkdir(parents=True, exist_ok=True)


    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(GPU), MPLBACKEND="Agg",
               KEY_SELECTOR_SOURCE_DIR=str(HERE.parent), KEY_SELECTOR_LONG_CANDIDATES="1",
               PAIR_TOKEN_REPLAY="1" if token_replay else "0",
               KEY_SELECTOR_STRICT_QUESTION_BUDGET="1" if REQUIRE_QUESTION else "0",
               PYTHONPATH=os.pathsep.join([str(HERE.parent), str(VCACHE), str(ROOT / "tm3-training/deps"), os.getenv("PYTHONPATH", "")]))
    pairs_file = DATASET.with_name(f"{DATASET.stem}_pairs.jsonl")
    if JUDGE == "off" and not pairs_file.is_file():
        raise FileNotFoundError(f"{pairs_file}：JUDGE=off 需要本地标签")
    entry = [str(HERE / "pair_replay.py"), MODEL]

    env.setdefault("TM3_API_LIMIT", str(JUDGE_API_LIMIT))

    if type(JUDGE_RETRIES) is not int or JUDGE_RETRIES < 0:
        raise ValueError("JUDGE_RETRIES 应为非负整数")
    env.update(TM3_ONLINE=JUDGE, TM3_PLOTS="1", TM3_JUDGE_RETRIES=str(JUDGE_RETRIES))

    if JUDGE != "off" and not env.get("GR_API_KEY"):
        env["TM3_CONFIG"] = str(JUDGE_CONFIG.resolve())
    # Persist one immutable checkpoint per run. Only scratch files are temporary.
    output = Path(tempfile.mkdtemp(prefix=time.strftime("eval_%Y%m%d_%H%M%S_"), dir=output))
    pending = [(ob, delta, output / f"ob{ob}_delta{delta}") for ob, delta in grid]
    model = None
    if checkpoint is not None:
        model = output / f"{MODEL}.ckpt"
        partial = model.with_suffix(".partial")
        with checkpoint.open("rb") as src, partial.open("xb") as dst:
            before = os.fstat(src.fileno())
            shutil.copyfileobj(src, dst, length=8 << 20)
            if dst.tell() != before.st_size or os.fstat(src.fileno()).st_mtime_ns != before.st_mtime_ns:
                raise RuntimeError(f"复制过程中权重发生变化，请重试 {checkpoint}")
        partial.chmod(0o444)
        partial.replace(model)
        print(f"Checkpoint {checkpoint} -> {model}", flush=True)
    config = dict(model=MODEL, source=checkpoint, snapshot=model, dataset=DATASET, bge=BGE,
                  bart=BART, max_new_tokens=MAX_NEW_TOKENS, grid=grid, min_k=MIN_K, max_k=MAX_K,
                  top_k=TOP_K, token_replay=token_replay, require_question=REQUIRE_QUESTION,
                  judge=JUDGE, max_samples=MAX_SAMPLES, seed=42)
    (output / "config.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="scratch_", dir=output) as scratch:
        env.update(TMPDIR=scratch, TEMP=scratch, TMP=scratch)
        print(f"结果目录 {output}", flush=True)
        python = str(PYTHON) if PYTHON.exists() else sys.executable
        command = [python, *entry,
                   "--dataset", str(DATASET.resolve()), "--embedding-model-path", str(BGE.resolve()),
                   "--device", os.getenv("PAIR_EVAL_DEVICE", "cuda"), "--seed", "42",
                   "--selector-space-concat-keywords", "--selector-similarity-mode", "concatenated_cosine",
                   "--selector-rerank-top-k", str(TOP_K), "--question-weight", "0.7", "--cache-size", "100000"]
        if MODEL == "generator":
            command.extend(["--key-generator-checkpoint", str(model), "--key-generator-model", str(BART.resolve()),
                            "--key-generator-max-new-tokens", str(MAX_NEW_TOKENS)])
        elif MODEL in ("selector", "joint"):
            command.extend(["--key-selector-checkpoint", str(model),
                            "--key-selector-min-k", str(MIN_K), "--key-selector-max-k", str(MAX_K),
                            "--selector-filter-profile", "classification",
                            "--selector-word-tokenizer", "spacy-noun-chunks"])
            if REQUIRE_QUESTION:
                command.append("--selector-require-question-keyword")
        if MAX_SAMPLES:
            command.extend(["--max-samples", str(MAX_SAMPLES)])


        failed = []
        for ob, delta, folder in pending:
            for attempt in range(MAX_RETRIES + 1):
                try:
                    folder.mkdir()
                except FileExistsError:
                    print(f"跳过已有目录 {folder}", flush=True)
                    break
                args = command + ["--min-observations", str(ob), "--delta", str(delta), "--output-dir", str(folder)]
                print(f"运行 OB={ob}, delta={delta}，第 {attempt + 1}/{MAX_RETRIES + 1} 次，目录 {folder}", flush=True)
                result = subprocess.run(args, cwd=VCACHE, env=env)
                pdf_count = len(list(folder.rglob("*.pdf"))) if result.returncode == 0 else 0
                if pdf_count:
                    print(f"已生成 {pdf_count} 张 PDF，目录 {folder}", flush=True)
                    break
                error = f"子进程退出码 {result.returncode}" if result.returncode else "未生成 PDF"
                failure_index = 1
                failure_dir = folder.with_name(f"{folder.name}_failed{failure_index}")
                while failure_dir.exists():
                    failure_index += 1
                    failure_dir = folder.with_name(f"{folder.name}_failed{failure_index}")
                folder.rename(failure_dir)
                print(f"{error}，日志目录 {failure_dir}", file=sys.stderr, flush=True)
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_DELAY_SECONDS)
            else:
                failed.append(folder.name)

        if failed:
            raise SystemExit(f"以下参数组重试后仍失败：{', '.join(failed)}。结果目录 {output}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="*", help="A B C generator joint 或 all")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    groups = args.groups or GROUPS
    groups = list(PRESETS) if groups == ["all"] else list(dict.fromkeys(groups))
    if not groups or set(groups) - PRESETS.keys():
        parser.error("请选择 A B C generator joint 或 all")
    for group in groups:
        evaluate(group, args.check)
