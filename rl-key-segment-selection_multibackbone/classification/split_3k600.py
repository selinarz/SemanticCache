"""Rebuild the 2026-12-22 Classification split from the original Hugging Face parquet."""
import argparse
import hashlib
import json
import os
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SOURCE_HASH = "2dd9eea5aec365ac614e43961e1a6341c88685eb3f1acf362f21c1998985707a"
EXPECTED = {
    "train": "65b5ce585fa16ee7321091849a5f7a1c5df7a97b92485bea0475ad24ef7e75e5",
    "validation": "ffe7762b6a11a26a1e00fe89eb2c362a76abb61a044403b7fe9dbdb14d481a6b",
    "test": "feb02b9c36929ac07cdfc68635891f0dd0ae87fdbe87c0a00203411c1fd61900",
    "test_idset_only": "80920f417abe9f929f07b523517cd488ed2156e57f155791c1c63a89bd222813",
}
SPLITS = ("train", "validation", "test")


def rebuild_original_split(source, out):
    # The original 10k split determines both the eligible rows and their order.
    parquet = pq.ParquetFile(source)
    columns = ["dataset_name", "prompt", "response_llama_3_8b"]
    metadata = parquet.read(columns=columns)
    tasks, prompts, responses = [metadata[c].to_pylist() for c in columns]
    keys = [(task, response.strip().casefold()) for task, response in zip(tasks, responses)]
    assert all(task and label for task, label in keys)
    key_to_id = {key: i for i, key in enumerate(sorted(set(keys)), start=1)}
    ids = [key_to_id[key] for key in keys]
    groups = defaultdict(list)
    for i, prompt in enumerate(prompts):
        groups[prompt.strip()].append(i)
    pools = defaultdict(list)
    mixed_groups = 0
    for rows in groups.values():
        row_ids = {ids[i] for i in rows}
        if len(row_ids) == 1:
            pools[ids[rows[0]]].append(rows)
        else:
            mixed_groups += 1  # Keep conflicting labels together in test.

    rng = random.Random(42)
    minimum = {"train": 50, "validation": 8, "test": 15}
    available = {i: sum(map(len, pool)) for i, pool in pools.items()}
    eligible = sorted(i for i, n in available.items() if n >= sum(minimum.values()))
    weight_total = sum(available[i] for i in eligible)

    def allocate(total, floor, capacity):
        quotas = {i: floor for i in eligible}
        assert sum(quotas.values()) <= total <= sum(capacity.values())
        for _ in range(total - sum(quotas.values())):
            winner = max(
                (i for i in eligible if quotas[i] < capacity[i]),
                key=lambda i: total * available[i] / weight_total - quotas[i],
            )
            quotas[winner] += 1
        return quotas

    val_counts = allocate(200, minimum["validation"], {
        i: available[i] - minimum["train"] - minimum["test"] for i in eligible
    })
    train_counts = allocate(10000, minimum["train"], {
        i: available[i] - val_counts[i] - minimum["test"] for i in eligible
    })

    def take(pool, count):
        picked, remaining = [], []
        for group in pool:
            if len(group) <= count:
                picked.extend(group)
                count -= len(group)
            else:
                remaining.append(group)
        if count:
            raise ValueError(f"Could not allocate {count} remaining rows without splitting prompts")
        return picked, remaining

    assignment = ["test"] * len(ids)
    for i in eligible:
        pool = pools[i]
        rng.shuffle(pool)
        validation, pool = take(pool, val_counts[i])
        train, _ = take(pool, train_counts[i])
        for index in validation:
            assignment[index] = "validation"
        for index in train:
            assignment[index] = "train"

    counts = {s: Counter(i for i, split in zip(ids, assignment) if split == s) for s in minimum}
    assert [sum(counts[s].values()) for s in minimum] == [10000, 200, 34800]
    assert counts["validation"].keys() <= counts["train"].keys() <= counts["test"].keys()
    assert all(counts[s][i] >= minimum[s] for i in eligible for s in minimum)
    assert all(len({assignment[i] for i in rows}) == 1 for rows in groups.values())

    schema = parquet.schema_arrow.append(pa.field("ID_Set", pa.int64()))
    writers = {s: pq.ParquetWriter(out / f"{s}.parquet", schema, compression="zstd") for s in minimum}
    try:
        offset = 0
        for batch in parquet.iter_batches(batch_size=256):
            stop = offset + batch.num_rows
            table = pa.Table.from_batches([batch]).append_column("ID_Set", pa.array(ids[offset:stop]))
            for s, writer in writers.items():
                indices = [j for j, split in enumerate(assignment[offset:stop]) if split == s]
                if indices:
                    writer.write_table(table.take(indices), row_group_size=256)
            offset = stop
    finally:
        for writer in writers.values():
            writer.close()
    for s in minimum:
        assert pq.ParquetFile(out / f"{s}.parquet").metadata.num_rows == sum(counts[s].values())
    summary = {
        "source": str(source),
        "seed": 42,
        "label_rule": "dataset_name + stripped casefolded response_llama_3_8b",
        "minimum_rows_per_training_id_set": minimum,
        "duplicate_prompt_key": "prompt.strip()",
        "cross_label_prompt_groups_kept_in_test": mixed_groups,
        "splits": {s: {"rows": sum(c.values()), "id_sets": len(c)} for s, c in counts.items()},
        "id_sets": [
            {"ID_Set": i, "dataset_name": key[0], "normalized_response": key[1],
             **{s: counts[s][i] for s in minimum}}
            for key, i in key_to_id.items()
        ],
    }
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def allocate(total, minimum, limits, weights):
    quotas = dict.fromkeys(sorted(limits), minimum)
    weight_sum = sum(weights.values())
    for _ in range(total - sum(quotas.values())):
        winner = max((i for i in quotas if quotas[i] < limits[i]),
                     key=lambda i: total * weights[i] / weight_sum - quotas[i])
        quotas[winner] += 1
    return quotas


def build(old, out, summary):
    rows = {s: pq.read_table(old / f"{s}.parquet", columns=["prompt", "ID_Set"]).to_pylist()
            for s in SPLITS}
    freq = Counter(r["prompt"].strip() for part in rows.values() for r in part)
    train, val = defaultdict(list), defaultdict(list)
    for split, pool in [("train", train), ("validation", val)]:
        for row in rows[split]:
            key = row["prompt"].strip()
            if freq[key] == 1:
                pool[row["ID_Set"]].append(key)
    ids = sorted(train)
    weights = Counter(r["ID_Set"] for r in rows["train"])
    v = allocate(600, 20, {i: len(train[i]) + len(val[i]) - 35 for i in ids},
                 dict.fromkeys(ids, 1))
    t = allocate(3000, 35, {i: len(train[i]) - max(0, v[i] - len(val[i])) for i in ids},
                 weights)
    rng = random.Random(42)
    assignment = {}
    for i in ids:
        rng.shuffle(train[i])
        rng.shuffle(val[i])
        assignment.update(dict.fromkeys(train[i][:t[i]], "train"))
        assignment.update(dict.fromkeys((val[i] + train[i][t[i]:])[:v[i]], "validation"))

    # Preserve the original train -> validation -> test traversal, including duplicates.
    counts = {s: Counter() for s in SPLITS}
    unique = {s: set() for s in SPLITS}
    writers = {}
    try:
        for s in SPLITS:
            for batch in pq.ParquetFile(old / f"{s}.parquet").iter_batches(batch_size=512):
                by_dest = defaultdict(list)
                for j, prompt in enumerate(batch.column("prompt").to_pylist()):
                    key = prompt.strip()
                    dest = assignment.get(key, "test")
                    by_dest[dest].append(j)
                    unique[dest].add(key)
                for dest, indices in by_dest.items():
                    if dest not in writers:
                        writers[dest] = pq.ParquetWriter(out / f"{dest}.parquet", batch.schema,
                                                        compression="zstd")
                    part = batch.take(indices)
                    counts[dest].update(part.column("ID_Set").to_pylist())
                    writers[dest].write_batch(part)
    finally:
        for writer in writers.values():
            writer.close()
    pq.write_table(pq.read_table(out / "test.parquet", columns=["prompt", "ID_Set"]),
                   out / "test_idset_only.parquet")
    summary.update(minimum_rows_per_training_id_set=dict(train=35, validation=20, test=15),
                   original_test_retained=True, train_and_validation_singletons_only=True,
                   splits={s: dict(rows=sum(c.values()), id_sets=len(c), unique_prompts=len(unique[s]))
                           for s, c in counts.items()})
    for row in summary["id_sets"]:
        row.update({s: counts[s][row["ID_Set"]] for s in SPLITS})
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def verify(out):
    for name, expected in EXPECTED.items():
        fields = ["prompt", "ID_Set"] if name == "test_idset_only" else [
            "id", "dataset_name", "prompt", "response_llama_3_8b", "ID_Set"]
        rows = pq.read_table(out / f"{name}.parquet", columns=fields).to_pylist()
        payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"{name}: content or row order differs from reference")
        print(f"PASS {name}: {len(rows)} rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv(
        "DATA_ROOT", "/data1/zhengzishan/SemBenchmarkClassification")))
    parser.add_argument("--input", type=Path, help="Original 45,000-row train.parquet")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--metadata-only-test", action="store_true",
                        help="Run both splits on key columns only without publishing files")
    args = parser.parse_args()
    source = args.input or args.data_root / "train.parquet"
    dest = args.output_dir or args.data_root / "split_train3000_val600_seed42"
    if args.verify_only:
        return verify(dest)
    if dest.exists() and not args.metadata_only_test:
        raise SystemExit(f"Already exists: {dest}. Use --verify-only or a new --output-dir.")
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != SOURCE_HASH:
        raise SystemExit("Source SHA256 mismatch. Use the original Classification train.parquet.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".split3k-") as workspace:
        work = Path(workspace)
        old, new = work / "original", work / "result"
        old.mkdir()
        new.mkdir()
        src = source
        if args.metadata_only_test:
            src = work / "keys.parquet"
            pq.write_table(pq.read_table(source, columns=[
                "id", "dataset_name", "prompt", "response_llama_3_8b"]), src)
        print("Rebuilding 10000/200/34800", flush=True)
        summary = rebuild_original_split(src, old)
        summary["source"] = str(source.resolve())
        print("Rebuilding 3000/600/41400", flush=True)
        build(old, new, summary)
        verify(new)
        if not args.metadata_only_test:
            new.rename(dest)
            print(dest)


if __name__ == "__main__":
    main()
