"""Adapt TM3 candidate judgments to the same plotters used by benchmark_ucloud."""
import json
from datetime import datetime
from types import SimpleNamespace


def draw(args, timings, storage):
    from benchmarks import benchmark as bench

    # A missed acceptable top-1 candidate is a false negative in pair replay.
    results = {
        "cache_hit_list": [int(hit) for hit, *_ in timings],
        "cache_miss_list": [int(not hit) for hit, *_ in timings],
        "tp_list": [int(hit and ok) for hit, ok, *_ in timings],
        "fp_list": [int(hit and not ok) for hit, ok, *_ in timings],
        "tn_list": [int(not hit and not ok) for hit, ok, *_ in timings],
        "fn_list": [int(not hit and ok) for hit, ok, *_ in timings],
        "latency_direct_list": [direct for _, _, direct, _ in timings],
        "latency_vcache_list": [cached for _, _, _, cached in timings],
        "observations_dict": {},
        "gammas_dict": {},
    }
    for item in storage.get_all_embedding_metadata_objects():
        key = str(item.embedding_id)
        results["observations_dict"][key] = getattr(item, "observations", {})
        results["gammas_dict"][key] = getattr(item, "gamma", None)

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    dataset = args.dataset.name
    embedding = args.embedding_model_path.name
    model = "Generator" if args.key_generator_checkpoint else "Selector"
    folder = args.output_dir / dataset / embedding / model / f"vcache_local_{args.delta}_run_1"
    folder.mkdir(parents=True, exist_ok=True)
    view = SimpleNamespace(**results, output_folder_path=str(folder), timestamp=stamp)
    results["latency_vectorq_list"] = results.pop("latency_vcache_list")
    results["config"] = vars(args)
    (folder / f"results_{stamp}.json").write_text(json.dumps(results, default=str))
    bench._apply_plot_color_overrides()
    bench.generate_individual_plots(view, font_size=bench.PLOT_FONT_SIZE, is_static=False, parameter=args.delta)
    bench.generate_combined_plots(dataset, embedding, model, str(args.output_dir), stamp,
                                  font_size=bench.PLOT_FONT_SIZE, keep_split=bench.KEEP_SPLIT)
