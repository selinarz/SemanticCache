from __future__ import annotations

import numpy as np
import torch
from tensordict.tensordict import TensorDict

from rl4co.envs.common.utils import Generator

from data import SegmentPair
from model import FrozenSegmentEncoder


class KeySegmentGenerator(Generator):
    """RL4CO Generator for already segmented prompt pairs."""

    def __init__(
        self,
        rows: list[SegmentPair],
        encoder: FrozenSegmentEncoder,
        *,
        device: torch.device,
        seed: int = 42,
        shuffle: bool = True,
    ):
        super().__init__()
        self.rows = rows
        self.encoder = encoder
        self.device = device
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self._rng = np.random.default_rng(self.seed)
        self._order = np.arange(len(self.rows))
        if self.shuffle:
            self._rng.shuffle(self._order)
        self._cursor = 0

    def __len__(self) -> int:
        return len(self.rows)

    def _next_indices(self, batch_size: int) -> list[int]:
        out: list[int] = []
        for _ in range(int(batch_size)):
            if self._cursor >= len(self._order):
                self._cursor = 0
                if self.shuffle:
                    self._rng.shuffle(self._order)
            out.append(int(self._order[self._cursor]))
            self._cursor += 1
        return out

    def from_indices(self, indices: list[int]) -> TensorDict:
        rows = [self.rows[int(i)] for i in indices]
        segments_a = [r.segments_a for r in rows]
        segments_b = [r.segments_b for r in rows]
        emb_a, mask_a = self.encoder.encode_nested(segments_a, self.device)
        emb_b, mask_b = self.encoder.encode_nested(segments_b, self.device)
        correct = torch.tensor([r.correct for r in rows], dtype=torch.float32, device=self.device)
        row_indices = torch.tensor(indices, dtype=torch.long, device=self.device)
        return TensorDict(
            {
                "segment_embeddings_a": emb_a,
                "segment_mask_a": mask_a,
                "segment_embeddings_b": emb_b,
                "segment_mask_b": mask_b,
                "correct": correct,
                "row_indices": row_indices,
            },
            batch_size=[len(rows)],
            device=self.device,
        )

    def _generate(self, batch_size, **kwargs) -> TensorDict:
        if isinstance(batch_size, (list, tuple, torch.Size)):
            bs = int(batch_size[0])
        else:
            bs = int(batch_size)
        return self.from_indices(self._next_indices(bs))
