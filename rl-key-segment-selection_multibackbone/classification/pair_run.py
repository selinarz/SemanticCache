"""Process-local adapters for explicit pair supervision."""
import json
import os
import random
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from data import _prompt_sample


class ReviewedSampler:
    def __init__(self, rows, seed=42, prompt_catalog=None):
        if prompt_catalog is not None:
            raise ValueError("Pair sampling cannot use a class catalog")
        self.prompts = {}
        self.groups = defaultdict(lambda: [[], [], []])
        self.rng = random.Random(seed)
        root = os.environ.get("DATA_ROOT")
        config = Path(root) / "pairwise/hard_negative_probability.txt" if root else None
        self.hard_probability = float(config.read_text().strip()) if config and config.is_file() else 0.5
        if not 0 <= self.hard_probability <= 1:
            raise ValueError("Pair hard-negative probability must be in [0,1]")
        print(f"pair_hard_probability={self.hard_probability}", flush=True)
        for row in rows:
            anchor = _prompt_sample(row, "a")
            candidate = _prompt_sample(row, "b")
            self.prompts[anchor.key] = anchor
            self.prompts[candidate.key] = candidate
            group = self.groups[anchor.key]
            group[int(row.correct)].append(row)
            if not row.correct and row.metadata.get("negative_sampling") == "hard":
                group[2].append(row)
        self.anchor_keys = [key for key, group in self.groups.items() if group[0] and group[1]]
        if not self.anchor_keys:
            raise ValueError("No train anchor has both labels after filtering")

    def __len__(self):
        return len(self.anchor_keys)

    def sample(self, anchor_indices):
        result = []
        for index in anchor_indices:
            key = self.anchor_keys[int(index) % len(self)]
            negatives, positives, hard = self.groups[key]
            pool = hard if hard and self.rng.random() < self.hard_probability else negatives
            group = f"{key}:{self.rng.getrandbits(64):016x}"
            for role, choices in (("positive", positives), ("negative", pool)):
                row = self.rng.choice(choices)
                result.append(replace(row, metadata=dict(row.metadata, dynamic_anchor_key=key,
                                      dynamic_sample_group=group, dynamic_sample_role=role)))
        return result


def main():
    stage = sys.argv.pop(1)
    if stage == "labels":
        import generate_specificity_labels as search
        path = Path(sys.argv.pop(1))

        def reviewed_edges(rows, pools, rng):
            lookup = {row["pair_index"]: index for index, row in enumerate(rows)}
            with path.open() as source:
                return [(lookup[pair["pair_index_a"]], lookup[pair["pair_index_b"]], pair["correct"])
                        for pair in map(json.loads, source)]

        with patch.object(search, "pairs", reviewed_edges):
            search.main()
        return
    import KeySegmentGenerator as generator
    if stage == "joint":
        import train_generation_augmented_selector_rl as training
    else:
        import train_key_segment_selector_rl4co as training
    with patch.object(generator, "DynamicPromptPairSampler", ReviewedSampler):
        training.main()


if __name__ == "__main__":
    main()
