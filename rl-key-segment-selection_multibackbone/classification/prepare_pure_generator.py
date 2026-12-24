"""Restore the original ordered sampling inputs without saving raw data in Git."""
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from split_3k600 import verify


def prepare(split, out):
    verify(split)
    ref = json.loads(Path(__file__).with_name("generator_3k_reference.json").read_text())
    train, val = [
        pq.read_table(split / f"{name}.parquet", columns=["dataset_name", "ID_Set", "prompt"]).to_pylist()
        for name in ("train", "validation")
    ]
    pools = {}
    for i, indices in enumerate(ref["pools"]):
        if not 1 <= len(indices) <= 32 or not all(
            train[i]["dataset_name"] == train[j]["dataset_name"]
            and train[i]["ID_Set"] != train[j]["ID_Set"] for j in indices
        ):
            raise ValueError(f"Invalid negative pool for {i}")
        pools[str(i)] = list(map(str, indices))
    pairs = []
    for i, j, kind in ref["pairs"]:
        positive = kind == "positive"
        if (val[i]["ID_Set"] == val[j]["ID_Set"]) != positive or val[i]["prompt"] == val[j]["prompt"]:
            raise ValueError(f"Invalid validation pair {i}, {j}")
        pairs.append(dict(prompt_a=val[i]["prompt"], prompt_b=val[j]["prompt"],
                          correct=int(positive), negative_sampling=kind))
    if len(pools) != len(train) or Counter(p["negative_sampling"] for p in pairs) != {
        "positive": 600, "hard": 300, "random": 300
    }:
        raise ValueError("Incomplete sampling reference")
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("train_segments", [dict(r, pair_index=str(i)) for i, r in enumerate(train)]),
                       ("validation_pairs_unique", pairs)]:
        with (out / f"{name}.jsonl").open("w") as f:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=f)
    (out / "train_hard_negative_pools.json").write_text(json.dumps(pools))
    print(f"Prepared {len(train)} anchors and {len(pairs)} pairs in {out}")


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
