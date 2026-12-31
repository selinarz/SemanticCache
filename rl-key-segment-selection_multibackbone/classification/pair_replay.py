"""Ordered vCache replay with a sparse, directed feedback table."""
import json
import os
import random
import sys
from itertools import islice
from time import perf_counter
from unittest.mock import patch

from pair_data import read_split


class Feedback:
    def __init__(self, states, edges, output, online=None):
        self.online = online
        self.keys = list(states)
        self.edges = edges
        self.output = output

    def lookup(self, target, candidate):
        key = (self.keys[target], self.keys[candidate])
        if key not in self.edges and self.online:
            fallback_count = self.online.stats.get("judge_content_policy_fallback", 0)
            try:
                label = self.online.judge(*key)
            except Exception as exc:
                with (self.output / "missing_pairs.jsonl").open("a") as f:
                    print(json.dumps(dict(target_state_id=key[0], candidate_state_id=key[1],
                                          acceptable=None, error=type(exc).__name__)), file=f)
                raise
            self.edges[key] = self.edges[key[::-1]] = (int(label), False)
            with (self.output / "online_pairs.jsonl").open("a") as f:
                print(json.dumps(dict(target_state_id=key[0], candidate_state_id=key[1],
                                      acceptable=label, symmetric=True, model=self.online.model,
                                      mode=self.online.mode,
                                      content_policy_fallback=self.online.stats.get(
                                          "judge_content_policy_fallback", 0
                                      ) > fallback_count)), file=f)
        if key not in self.edges:
            missing = self.output / "missing_pairs.jsonl"
            missing.write_text(json.dumps(dict(target_state_id=key[0], candidate_state_id=key[1],
                                               acceptable=None)) + "\n")
            raise ValueError(f"Unreviewed pair {key}. Label {missing} and rerun.")
        return bool(self.edges[key][0])

    def answers_similar(self, *, id_set_a, id_set_b, **kwargs):
        return self.lookup(id_set_a, id_set_b)


def replay(cache, engine, states, feedback, args):
    policy = cache.vcache_policy
    rerank = bool(args.key_selector_checkpoint or getattr(args, "key_generator_checkpoint", None))
    plot = os.getenv("TM3_PLOTS") == "1"
    timings = []
    hits = correct_hits = comparisons = 0
    with (args.output_dir / "decisions.jsonl").open("w") as log:
        for index, (target, row) in enumerate(states.items()):
            started = perf_counter()
            prompt = row["prompt"]
            if feedback.online and feedback.online.mode == "generate":
                row["response"] = feedback.online.side(target)["answer"]
            start = perf_counter()
            candidates = policy.cache.get_knn(prompt=prompt, k=args.selector_rerank_top_k if rerank else 1)
            if candidates and rerank:
                scores = [(engine.selector_similarity(prompt, policy.cache.get_metadata(embedding_id=handle).prompt),
                           handle) for score, handle in candidates]
                candidates = [max(scores, key=lambda item: item[0])]
            retrieval = perf_counter() - start
            candidate = acceptable = None
            if candidates:
                handle = policy.cache.get_metadata(embedding_id=candidates[0][1]).id_set
                acceptable = feedback.lookup(index, handle)
                candidate = feedback.keys[handle]
                comparisons += 1
            cache.vcache_config.inference_engine.set_next_response(str(row["response"]))
            if plot:
                start = perf_counter()
                cache.vcache_config.inference_engine.create(prompt)
                direct = perf_counter() - start
            start = perf_counter()
            with patch.object(policy.cache, "get_knn", return_value=candidates):
                hit, _, _, neighbor = cache.infer_with_cache_info(prompt=prompt, system_prompt="", id_set=index)
            if plot:
                timings.append((bool(hit), bool(acceptable), direct, retrieval + (perf_counter() - start)))
            if candidates and neighbor.id_set != handle:
                raise RuntimeError("Cache candidate changed during replay")
            hits += int(hit)
            correct_hits += int(hit and acceptable is True)
            print(json.dumps(dict(target_state_id=target, candidate_state_id=candidate, hit=bool(hit),
                                  replay_seconds=perf_counter() - started,
                                  acceptable=acceptable)), file=log, flush=True)
    total = len(states)
    metrics = dict(queries=total, comparisons=comparisons, hits=hits, correct_hits=correct_hits,
                   wrong_hits=hits-correct_hits, hit_rate=hits/total, correct_hit_rate=correct_hits/total,
                   wrong_hits_per_request=(hits-correct_hits)/total, hit_precision=correct_hits/hits if hits else None)
    if feedback.online:
        metrics.update(online_mode=feedback.online.mode, judge_model=feedback.online.model,
                       temperature=0, thinking="disabled", judge_prompt="benchmarks/common/comparison.py",
                       online_stats=dict(feedback.online.stats))
    metrics["require_question_keyword"] = getattr(args, "selector_require_question_keyword", False)
    print(metrics)
    (args.output_dir / "pair_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    from pair_plots import plot_runs
    label = "Selector" if args.key_selector_checkpoint else "Base"
    if getattr(args, "key_generator_checkpoint", None):
        label = "Generator"
    plot_runs({label: args.output_dir}, args.output_dir)

    if plot:
        from pair_plots import draw
        draw(args, timings, cache.vcache_config.embedding_metadata_storage)


def build_engine(stage, args):
    """Share model loading and keyword selection with offline vCache."""
    from benchmarks import benchmark_ucloud as ucloud
    os.environ.update(BGE_MODEL_PATH=str(args.embedding_model_path), BGE_DEVICE=args.device,
                      BGE_TRUST_REMOTE_CODE="1", VCACHE_MIN_OBSERVATIONS=str(args.min_observations),
                      VCACHE_OUTPUT_DIR=str(args.output_dir))
    from benchmarks import benchmark as bench
    import numpy as np

    random.seed(args.seed)
    np.random.seed(args.seed)
    bench.torch.manual_seed(args.seed)
    inner = bench.BGEEmbeddingEngine(embedding_model=bench.BGEEmbeddingModel(device=args.device))
    if os.getenv("PAIR_EVAL_DEVICE") == "cpu":
        bench.torch.set_num_threads(2)
    if stage == "base_full_prompt":
        engine = inner
    elif stage == "base":
        engine = ucloud.UCloudQDocTimedEmbeddingEngine(inner, question_weight=args.question_weight,
                                                       joint_question_history=True)
    elif stage == "generator":
        from benchmarks import keyword_generator_loader
        from benchmark_pure_generator import Generator
        with patch.object(keyword_generator_loader, "load_keyword_generator", Generator):
            engine = ucloud.KeywordGeneratorEmbeddingEngine(inner, args)
    else:
        token_replay = stage in ("selector", "joint") and os.getenv("PAIR_TOKEN_REPLAY") == "1"
        engine_class = ucloud.KeySegmentSelectorEmbeddingEngine
        if token_replay:
            from prompt_tokens import PromptTokenEncoder
            class TokenReplay(engine_class):
                @bench.torch.no_grad()
                def _select_keywords(self, key):
                    enc = self.token_encoder
                    candidates = enc.candidates(key)
                    vectors, mask, required = enc.encode_prompts([key])
                    result = self._policy.select(vectors, mask, self._max_k, greedy=True,
                        min_k=self._min_k, required_mask=required,
                        require_one_from_mask=self._require_question_keyword)
                    indices = sorted(result.indices[0][result.selected_mask[0]].tolist())
                    if self._require_question_keyword and required.any() and not required[0, indices].any():
                        raise RuntimeError("Missing current question token")
                    self._selected_keywords[key] = dict(all_segments=candidates.texts,
                        selected_indices=indices, selected_keywords=[candidates.texts[i] for i in indices],
                        selected_text=enc.render(key, indices, " "), selected_spans=[],
                        selector_mode="prompt_tokens", selection_scope="full_prompt")
            engine_class = TokenReplay
        if stage == "joint":
            from benchmarks.benchmark_generation_augmented_selector import GenerationAugmentedEmbeddingEngine
            if token_replay:
                # Joint calls super()._select_keywords before appending the summary.
                class JointTokenReplay(GenerationAugmentedEmbeddingEngine, TokenReplay):
                    pass
                engine_class = JointTokenReplay
            else:
                engine_class = GenerationAugmentedEmbeddingEngine
        ucloud.configure_selector_filter(args, args.dataset, args.key_selector_checkpoint)
        engine = engine_class(inner, args.key_selector_checkpoint, max_k=args.key_selector_max_k,
                              min_k=args.key_selector_min_k, remove_stopwords=args.selector_remove_stopwords,
                              require_question_keyword=args.selector_require_question_keyword,
                              similarity_mode=args.selector_similarity_mode, space_concat_selected_keywords=True,
                              selector_mode=args.key_selector_mode, word_tokenizer=args.selector_word_tokenizer,
                              filter_profile=args.selector_filter_profile, distinct_words=args.selector_distinct_words)
        if token_replay:
            engine.token_encoder = PromptTokenEncoder(str(args.embedding_model_path)).to(engine._device)
            print("Token replay", engine._device, "require_question", engine._require_question_keyword, flush=True)
    return engine


def main():
    from benchmarks import benchmark_ucloud as ucloud

    stage = sys.argv.pop(1)
    args = ucloud._parse_args()
    split = args.dataset.stem
    mode = os.getenv("TM3_ONLINE", "off")
    states, edges = read_split(args.dataset.parent, split, allow_missing_pairs=mode != "off")
    pairs_file = args.dataset.with_name(f"{split}_pairs.jsonl")
    online = None
    if mode != "off":
        from tm3_online import OnlineJudge
        online = OnlineJudge(states, args.dataset, mode)
        if mode in ("compare", "generate"):
            edges = {}
        elif pairs_file.is_file():
            with pairs_file.open() as source:
                for line in source:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("symmetric") is True and row["acceptable"] is not None:
                        a,b = row["target_state_id"],row["candidate_state_id"]
                        if edges.setdefault((b,a), edges[a,b]) != edges[a,b]:
                            raise ValueError("Conflicting symmetric test labels")
    supplement = os.getenv("TM3_REVIEWED_PAIRS")
    if mode == "missing" and supplement:
        with open(supplement) as source, (args.output_dir / "supplemental_pairs.jsonl").open("w") as audit:
            for line in source:
                row = json.loads(line)
                a, b = row["target_state_id"], row["candidate_state_id"]
                if a not in states or b not in states or a == b or type(row["acceptable"]) is not bool:
                    raise ValueError("Invalid supplemental TM3 pair")
                label = int(row["acceptable"])
                for key in ([(a,b), (b,a)] if row.get("symmetric") is True else [(a,b)]):
                    if edges.setdefault(key, (label, False))[0] != label:
                        raise ValueError("Supplement conflicts with existing label")
                print(json.dumps(row), file=audit)
    if args.max_samples is not None:
        states = dict(islice(states.items(), args.max_samples))
    feedback = Feedback(states, edges, args.output_dir, online)
    engine = build_engine(stage, args)
    from benchmarks import benchmark as bench
    config = bench.VCacheConfig(
        inference_engine=bench.BenchmarkInferenceEngine(), embedding_engine=engine,
        vector_db=bench.HNSWLibVectorDB(similarity_metric_type=bench.SimilarityMetricType.COSINE,
                                       max_capacity=max(args.cache_size, len(states))),
        embedding_metadata_storage=bench.InMemoryEmbeddingMetadataStorage(),
        eviction_policy=bench.MRUEvictionPolicy(max_size=args.cache_size, watermark=0.99, eviction_percentage=0.1),
        similarity_evaluator=feedback,
    )
    with bench.VerifiedDecisionPolicy(delta=args.delta, insert_all=args.insert_all) as policy:
        cache = bench.VCache(config, policy)
        with patch.object(policy.executor, "submit", lambda function, *values: function(*values)), \
             patch.object(policy.callback_queue, "put", policy.callback_queue.callback_function):
            replay(cache, engine, states, feedback, args)


if __name__ == "__main__":
    main()
