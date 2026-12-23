import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as arrow
import pyarrow.parquet as parquet

from pair_data import read_split
from pair_replay import Feedback
from pair_run import ReviewedSampler
from data import SegmentPair


class PairModeTests(unittest.TestCase):
    def test_sparse_directed_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            parquet.write_table(arrow.table(dict(state_id=["a", "b", "c"], prompt=["one", "two", "three"])),
                                root / "test.parquet")
            path = root / "test_pairs.jsonl"
            pairs = [dict(target_state_id=target, candidate_state_id=candidate, acceptable=label)
                     for target, candidate, label in (("b", "a", 1), ("c", "b", 1), ("c", "a", 0), ("a", "b", None))]
            path.write_text("".join(json.dumps(pair) + "\n" for pair in pairs))
            states, edges = read_split(root, "test")
            feedback = Feedback(states, edges, root)
            self.assertTrue(feedback.lookup(1, 0))
            self.assertTrue(feedback.lookup(2, 1))
            self.assertFalse(feedback.lookup(2, 0))
            with self.assertRaisesRegex(ValueError, "Unreviewed"):
                feedback.lookup(0, 1)
            self.assertEqual(json.loads((root / "missing_pairs.jsonl").read_text()), pairs[-1])
            with path.open("a") as output:
                print(json.dumps(dict(pairs[0], acceptable=0)), file=output)
            with self.assertRaisesRegex(ValueError, "conflicting"):
                read_split(root, "test")

    def test_balanced_sampling(self):
        rows = [SegmentPair(["one"], ["two"], label, dict(pair_index_a=target, pair_index_b=candidate))
                for target, candidate, label in (("a", "b", 1), ("a", "c", 0), ("b", "c", 1))]
        sampler = ReviewedSampler(rows)
        self.assertEqual(len(sampler), 1)
        batch = sampler.sample(range(50))
        self.assertEqual([(row.metadata["pair_index_a"], row.metadata["pair_index_b"], row.correct)
                          for row in batch], [("a", "b", 1), ("a", "c", 0)] * 50)
        with self.assertRaisesRegex(ValueError, "both labels"):
            ReviewedSampler(rows[:1])


if __name__ == "__main__":
    unittest.main()
