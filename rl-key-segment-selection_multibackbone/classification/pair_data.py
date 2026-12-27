"""Directed reuse labels. Only explicitly reviewed edges enter training."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as parquet


def identifier(value):
    if type(value) not in (int, str) or not str(value).strip():
        raise ValueError(f"Invalid state_id {value!r}")
    return str(value).strip()


def read_split(root, split, *, allow_missing_pairs=False):
    states = {}
    for row in parquet.read_table(root / f"{split}.parquet").to_pylist():
        key = identifier(row["state_id"])
        prompt = row["prompt"]
        if key in states or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{split}: duplicate state or empty prompt {key}")
        states[key] = dict(pair_index=f"{split}:{key}", prompt=prompt,
                           response=row.get("answer") or row.get("response") or key)
    if not states:
        raise ValueError(f"{split}: no states")
    edges = {}
    pairs_file = root / f"{split}_pairs.jsonl"
    try:
        source = pairs_file.open()
    except FileNotFoundError:
        if allow_missing_pairs:
            return states, edges
        raise
    with source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            target = identifier(row["target_state_id"])
            candidate = identifier(row["candidate_state_id"])
            label = row["acceptable"]
            if target not in states or candidate not in states or target == candidate:
                raise ValueError(f"{split} line {number}: invalid endpoints {target}, {candidate}")
            if label is None:
                continue
            if label not in (0, 1):
                raise ValueError(f"{split} line {number}: expected boolean or 0/1")
            edge = (int(label), row.get("negative_sampling") == "hard" and not label)
            if edges.setdefault((target, candidate), edge) != edge:
                raise ValueError(f"{split} line {number}: conflicting duplicate pair")
            # A mutual label is stored once. Both endpoints can anchor training.
            if split != "test" and row.get("symmetric") is True:
                if edges.setdefault((candidate, target), edge) != edge:
                    raise ValueError(f"{split} line {number}: conflicting symmetric label")
    return states, edges


def segment(prompt):
    from benchmarks.selector_tokenizer import STOPWORDS, PROPER_SPELLINGS
    from segment_prompts import segment_prompt

    for tokenizer in ("spacy-noun-chunks", "spacy"):
        terms = segment_prompt(prompt, granularity="word", word_tokenizer=tokenizer,
                               keep_section=False, remove_stopwords=False)
        filtered = [term for term in terms if term.strip().casefold() not in STOPWORDS
                    or term.strip() in PROPER_SPELLINGS]
        if len({term.strip().casefold() for term in filtered}) >= 2:
            return filtered
    if len({term.strip().casefold() for term in terms}) < 2:
        raise ValueError(f"Need two distinct terms in {prompt[:80]!r}")
    return terms


def write_rows(path, rows):
    with path.open("w") as output:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=output)


def prepare(root, dest):
    dest.mkdir(parents=True, exist_ok=True)
    seen = set()
    for split in ("train", "validation"):
        states, edges = read_split(root, split)
        if seen.intersection(states):
            raise ValueError("Overlapping train and validation state IDs")
        seen.update(states)
        classes = defaultdict(set)
        for (target, candidate), (label, hard) in edges.items():
            classes[target].add(label)
        eligible = sum(len(labels) == 2 for labels in classes.values())
        if {label for label, hard in edges.values()} != {0, 1} or (split == "train" and not eligible):
            raise ValueError(f"{split}: need both classes and a train anchor with both labels")
        used = {key for edge in edges for key in edge}
        for key in used:
            states[key]["segments"] = segment(states[key]["prompt"])
        write_rows(dest / f"{split}_segments.jsonl", (states[key] for key in states if key in used))
        with (dest / f"{split}_pairs.jsonl").open("w") as output:
            for (target, candidate), (label, hard) in edges.items():
                pair = dict(correct=label, negative_sampling="positive" if label else "hard" if hard else "random")
                for side, key in (("a", target), ("b", candidate)):
                    pair.update({f"{field}_{side}": value for field, value in states[key].items()})
                print(json.dumps(pair, ensure_ascii=False), file=output)
        print(split, "states", len(used), "pairs", len(edges), "balanced anchors", eligible)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
