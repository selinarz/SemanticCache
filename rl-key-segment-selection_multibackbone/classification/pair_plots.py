"""Plot saved TM3 replay decisions without accessing the API or GPU."""
import argparse
import json
from datetime import datetime
from types import SimpleNamespace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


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


def read_run(folder, partial=False):
    folder = Path(folder)
    with (folder / "decisions.jsonl").open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError("No completed requests")
    hit = np.array([r["hit"] for r in rows], dtype=bool)
    good = np.array([r["acceptable"] is True for r in rows])
    if any(r["hit"] and r["acceptable"] is None for r in rows):
        raise ValueError("Missing verdict on a hit")
    n = np.arange(1, len(rows)+1)
    hits = hit.cumsum()
    correct = (hit & good).cumsum()
    metrics = folder / "pair_metrics.json"
    if not partial:
        final = json.loads(metrics.read_text())
        for key, value in (("queries",len(rows)), ("hits",hits[-1]), ("correct_hits",correct[-1])):
            if final[key] != value:
                raise ValueError(f"Inconsistent {key} in {folder}")
    data = dict(cache_hit_rate=hits/n, correct_cache_hit_rate=correct/n,
                error_rate=(hits-correct)/n,
                hit_precision=np.divide(correct,hits,out=np.full(len(n),np.nan),where=hits>0),
                cache_miss_rate=1-hits/n, cache_hits=hits, correct_hits=correct,
                wrong_hits=hits-correct)
    # Only the selected candidate has a known verdict on every comparison.
    judged = np.array([r["acceptable"] is not None for r in rows])
    compared = judged.cumsum()
    available = good.cumsum()
    def ratio(num, denom):
        return np.divide(num, denom, out=np.full(len(rows), np.nan), where=denom>0)
    data.update(candidate_accuracy=ratio(((hit==good)&judged).cumsum(),compared),
                candidate_recall=ratio(correct,available),
                candidate_f1=ratio(2*correct,hits+available))
    if all("replay_seconds" in r for r in rows):
        duration = np.cumsum([r["replay_seconds"] for r in rows])
        data.update(duration=duration, avg_latency=duration*1000/n)
    return [r["target_state_id"] for r in rows], data


TITLES = dict(cache_hit_rate="Cache hit rate", correct_cache_hit_rate="Correct hits / requests",
              error_rate="Wrong hits / requests", hit_precision="Correct hits / hits",
              cache_miss_rate="Cache miss rate", cache_hits="Cache hits",
              correct_hits="Correct cache hits", wrong_hits="Wrong cache hits",
              candidate_accuracy="Selected candidate: accuracy",
              candidate_recall="Selected candidate: recall",
              candidate_f1="Selected candidate: F1",
              duration="Replay duration (s)", avg_latency="Mean replay time (ms)")


def plot_runs(folders, output, partial=False):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    runs = {name:read_run(path,partial) for name,path in folders.items()}
    ids = next(iter(runs.values()))[0]
    if any(keys != ids for keys,_ in runs.values()):
        raise ValueError("Comparison requires the same ordered test requests")
    names = [k for k in TITLES if all(k in data for _,data in runs.values())]
    title = "TM3   /   " + " vs ".join(runs) + f"   /   {len(ids):,} requests"
    if partial:
        title += "   /   PARTIAL"
    def panel(ax, key):
        rate = key.startswith("candidate_") or key.endswith("rate") or key=="hit_precision"
        for label,(_,data) in runs.items():
            v = data[key]
            end = ("N/A" if np.isnan(v[-1]) else
                   f"{v[-1]:.2%}" if rate else f"{v[-1]:,.2f}" if key in ("avg_latency","duration") else str(v[-1]))
            ax.step(np.arange(1,len(v)+1),v,where="post",lw=1.7,
                    color="#C45227" if label=="Selector" else "#116A8B",label=f"{label}   {end}")
        if rate:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            if key=="hit_precision" or not any(np.any(d[key]) for _,d in runs.values()):
                ax.set_ylim(0,1.04)
        if key!="cache_miss_rate":
            ax.set_ylim(bottom=0)
        ax.set_title(TITLES[key],loc="left",weight="bold",color="#163348")
        ax.grid(axis="y",alpha=.22)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(frameon=False,fontsize=9)
        ax.set_xlabel("Requests processed")
        ax.set_xlim(1,max(len(ids),2))
    def save(fig,stem):
        fig.suptitle(title,fontsize=13,weight="bold")
        for ext in ("png","pdf"):
            fig.savefig(output/f"{stem}.{ext}",dpi=160,bbox_inches="tight")
        plt.close(fig)
    for key in names:
        fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
        panel(ax,key)
        save(fig,key)
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for ax,key in zip(axes.flat,names[:4]):
        panel(ax,key)
    save(fig,"cache_summary")
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for ax,key in zip(axes.flat,("candidate_accuracy","hit_precision","candidate_recall","candidate_f1")):
        panel(ax,key)
    save(fig,"selected_candidate_accuracy_precision_recall_f1")
    print("Plots saved to", output)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",type=Path)
    parser.add_argument("--selector",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    folders={k:v for k,v in (("Base",args.base),("Selector",args.selector)) if v}
    if not folders:
        parser.error("Supply --base or --selector")
    plot_runs(folders,args.output,args.partial)
