import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


@dataclass
class SegmentPair:
    segments_a: list[str]
    segments_b: list[str]
    correct: float
    metadata: dict[str, Any]


def _segments(value: Any, field: str) -> list[str]:
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
            if isinstance(decoded, list):
                value = decoded
        except json.JSONDecodeError:
            value = [value]
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a JSON list of strings")
    result = [str(item).strip() for item in value if str(item).strip()]
    if not result:
        raise ValueError(f"{field} must contain at least one non-empty segment")
    return result


def load_jsonl(path: str | Path) -> list[SegmentPair]:
    rows: list[SegmentPair] = []
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if "segments_a" not in obj or "segments_b" not in obj or "correct" not in obj:
                raise ValueError(
                    f"{path}:{line_no}: required fields are segments_a, segments_b, correct"
                )
            label = float(obj["correct"])
            if label not in (0.0, 1.0):
                raise ValueError(f"{path}:{line_no}: correct must be 0 or 1")
            rows.append(
                SegmentPair(
                    segments_a=_segments(obj["segments_a"], "segments_a"),
                    segments_b=_segments(obj["segments_b"], "segments_b"),
                    correct=label,
                    metadata={k: v for k, v in obj.items() if k not in {"segments_a", "segments_b", "correct"}},
                )
            )
    if not rows:
        raise ValueError(f"No samples found in {path}")
    return rows


class SegmentPairDataset(Dataset):
    def __init__(self, rows: list[SegmentPair]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> SegmentPair:
        return self.rows[index]


def collate_segment_pairs(batch: list[SegmentPair]) -> dict[str, Any]:
    return {
        "segments_a": [x.segments_a for x in batch],
        "segments_b": [x.segments_b for x in batch],
        "correct": torch.tensor([x.correct for x in batch], dtype=torch.float32),
        "metadata": [x.metadata for x in batch],
    }
