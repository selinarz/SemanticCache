"""Ordered vCache replay with a sparse, directed feedback table."""
import json
import os
import random
import sys
from unittest.mock import patch

from pair_data import read_split


class Feedback:
    def __init__(self, states, edges, output):
        self.keys = list(states)
        self.edges = edges
        self.output = output

    def lookup(self, target, candidate):
        key = (self.keys[target], self.keys[candidate])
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
    hits = correct_hits = comparisons = 0
    with (args.output_dir / "decisions.jsonl").open("w") as log:
        for index, (target, row) in enumerate(states.items()):
            prompt = row["prompt"]
            candidates = policy.cache.get_knn(prompt=prompt, k=args.selector_rerank_top_k if args.key_selector_checkpoint else 1)
            if candidates and args.key_selector_checkpoint:
                scores = [(engine.selector_similarity(prompt, policy.cache.get_metadata(embedding_id=handle).prompt),
                           handle) for score, handle in candidates]
                candidates = [max(scores, key=lambda item: item[0])]
            candidate = acceptable = None
            if candidates:
                handle = policy.cache.get_metadata(embedding_id=candidates[0][1]).id_set
                acceptable = feedback.lookup(index, handle)
                candidate = feedback.keys[handle]
                comparisons += 1
            cache.vcache_config.inference_engine.set_next_response(str(row["response"]))
            with patch.object(policy.cache, "get_knn", return_value=candidates):
                hit, _, _, neighbor = cache.infer_with_cache_info(prompt=prompt, system_prompt="", id_set=index)
            if candidates and neighbor.id_set != handle:
                raise RuntimeError("Cache candidate changed during replay")
            hits += int(hit)
            correct_hits += int(hit and acceptable is True)
            print(json.dumps(dict(target_state_id=target, candidate_state_id=candidate, hit=bool(hit),
                                  acceptable=acceptable)), file=log, flush=True)
    total = len(states)
    metrics = dict(queries=total, comparisons=comparisons, hits=hits, correct_hits=correct_hits,
                   wrong_hits=hits-correct_hits, hit_rate=hits/total, correct_hit_rate=correct_hits/total,
                   wrong_hits_per_request=(hits-correct_hits)/total, hit_precision=correct_hits/hits if hits else None)
    print(metrics)
    (args.output_dir / "pair_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def main():
    from benchmarks import benchmark_ucloud as ucloud

    stage = sys.argv.pop(1)
    args = ucloud._parse_args()
    states, edges = read_split(args.dataset.parent, "test")
    feedback = Feedback(states, edges, args.output_dir)
    os.environ.update(BGE_MODEL_PATH=str(args.embedding_model_path), BGE_DEVICE=args.device,
                      BGE_TRUST_REMOTE_CODE="1", VCACHE_MIN_OBSERVATIONS=str(args.min_observations),
                      VCACHE_OUTPUT_DIR=str(args.output_dir))
    from benchmarks import benchmark as bench
    import numpy as np

    random.seed(args.seed)
    np.random.seed(args.seed)
    bench.torch.manual_seed(args.seed)
    inner = bench.BGEEmbeddingEngine(embedding_model=bench.BGEEmbeddingModel(device=args.device))
    if stage == "base":
        engine = ucloud.UCloudQDocTimedEmbeddingEngine(inner, question_weight=args.question_weight,
                                                       joint_question_history=True)
    else:
        engine_class = ucloud.KeySegmentSelectorEmbeddingEngine
        if stage == "joint":
            from benchmarks.benchmark_generation_augmented_selector import GenerationAugmentedEmbeddingEngine
            engine_class = GenerationAugmentedEmbeddingEngine
        ucloud.configure_selector_filter(args, args.dataset, args.key_selector_checkpoint)
        engine = engine_class(inner, args.key_selector_checkpoint, max_k=args.key_selector_max_k,
                              min_k=args.key_selector_min_k, remove_stopwords=args.selector_remove_stopwords,
                              similarity_mode=args.selector_similarity_mode, space_concat_selected_keywords=True,
                              selector_mode=args.key_selector_mode, word_tokenizer=args.selector_word_tokenizer,
                              filter_profile=args.selector_filter_profile, distinct_words=args.selector_distinct_words)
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
