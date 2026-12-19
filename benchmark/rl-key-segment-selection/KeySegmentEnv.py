from __future__ import annotations

import torch
from tensordict.tensordict import TensorDict
from torch.utils.data import Dataset
from torchrl.data import (
    BoundedTensorSpec,
    CompositeSpec,
    DiscreteTensorSpec,
    UnboundedContinuousTensorSpec,
)

from rl4co.envs.common.base import RL4COEnvBase

from data import SegmentPair
from KeySegmentGenerator import KeySegmentGenerator
from key_segment_utils import GENERIC_WORDS
from model import FrozenSegmentEncoder


class KeySegmentEnv(RL4COEnvBase):
    """RL4CO environment for selecting keyword/short-segment subsets."""

    name = "key_segment_selection"

    def __init__(
        self,
        generator: KeySegmentGenerator,
        *,
        encoder: FrozenSegmentEncoder,
        max_k: int = 0,
        min_k: int = 1,
        device: torch.device | str = "cpu",
    ):
        super().__init__(check_solution=False, device=device)
        self.generator = generator
        self.encoder = encoder
        self.max_k = int(max_k)
        self.min_k = max(1, int(min_k))
        self.compute_device = torch.device(device)
        self.action_steps = self._infer_action_steps()
        self._make_spec()

    def _infer_action_steps(self) -> int:
        max_segments = 1
        for row in self.generator.rows[: min(len(self.generator.rows), 4096)]:
            max_segments = max(max_segments, len(row.segments_a), len(row.segments_b))
        if self.max_k and self.max_k > 0:
            return max(1, min(self.max_k, max_segments))
        return max(1, max_segments)

    def dataset(self, size: int | None = None, phase: str = "train", **kwargs):
        if size is None:
            batch_size = kwargs.get("batch_size", None)
            if isinstance(batch_size, (list, tuple, torch.Size)):
                size = int(batch_size[0])
            elif isinstance(batch_size, int):
                size = int(batch_size)
            else:
                size = len(self.generator)
        size = min(int(size), len(self.generator))

        class _KeySegmentDataset(Dataset):
            def __init__(self, env: KeySegmentEnv, size: int, extra: dict | None = None):
                self.env = env
                self.size = int(size)
                self._extra = dict(extra or {})

            def __len__(self):
                return self.size

            def __getitem__(self, idx):
                return int(idx)

            def collate_fn(self, batch):
                indices = [int(x) for x in batch]
                td = self.env.generator.from_indices(indices)
                if self._extra:
                    for key, value in self._extra.items():
                        if torch.is_tensor(value):
                            td[str(key)] = value[indices].to(td.device)
                        else:
                            td[str(key)] = value
                return td

            def add_key(self, key: str, value: torch.Tensor):
                """RL4CO rollout-baseline compatibility."""
                return _KeySegmentDataset(
                    self.env,
                    self.size,
                    extra={**self._extra, str(key): value},
                )

        return _KeySegmentDataset(self, size)

    def _reset(self, td: TensorDict | None = None, batch_size=None) -> TensorDict:
        if td is None:
            if batch_size is None:
                batch_size = [1]
            base_td = self.generator(batch_size=batch_size)
            td_out = base_td.empty()
            td_out.update(base_td)
        else:
            td_moved = td.to(self.compute_device)
            td_out = td_moved.empty()
            td_out.update(td_moved)
        return td_out

    def _step(self, td: TensorDict):
        batch = int(td.batch_size[0])
        done = torch.ones(batch, 1, dtype=torch.bool, device=self.compute_device)
        reward = torch.zeros(batch, 1, dtype=torch.float32, device=self.compute_device)
        return td, reward, done

    def _make_spec(self) -> None:
        sample = self.generator.from_indices([0])
        obs_spec = CompositeSpec(
            {
                key: UnboundedContinuousTensorSpec(
                    shape=value.shape,
                    dtype=value.dtype,
                    device=self.compute_device,
                )
                for key, value in sample.items()
                if isinstance(value, torch.Tensor)
            }
        )
        self.observation_spec = obs_spec
        self.action_spec = BoundedTensorSpec(
            low=-1,
            high=max(1, self.action_steps + 1),
            shape=(2 * self.action_steps,),
            dtype=torch.long,
            device=self.compute_device,
        )
        self.reward_spec = UnboundedContinuousTensorSpec(shape=(1,), device=self.compute_device)
        self.done_spec = DiscreteTensorSpec(n=2, shape=(1,), dtype=torch.bool, device=self.compute_device)

    def _selected_indices(self, action_row: torch.Tensor, side: str) -> list[int]:
        if side == "a":
            raw = action_row[: self.action_steps]
        else:
            raw = action_row[self.action_steps : 2 * self.action_steps]
        vals = [int(x) for x in raw.detach().cpu().tolist() if int(x) >= 0]
        return sorted(set(vals))

    def selected_text(self, row: SegmentPair, action_row: torch.Tensor, side: str) -> str:
        segments = row.segments_a if side == "a" else row.segments_b
        idxs = [i for i in self._selected_indices(action_row, side) if i < len(segments)]
        if not idxs:
            idxs = [0]
        return "\n".join(segments[i] for i in idxs)

    def get_reward(self, td: TensorDict, actions: torch.Tensor) -> torch.Tensor:
        return self._get_reward(td, actions)

    def _get_reward(self, td: TensorDict, actions: torch.Tensor) -> torch.Tensor:
        rows = [self.generator.rows[int(i)] for i in td["row_indices"].detach().cpu().tolist()]
        texts_a = [self.selected_text(row, actions[i], "a") for i, row in enumerate(rows)]
        texts_b = [self.selected_text(row, actions[i], "b") for i, row in enumerate(rows)]
        emb_a = self.encoder.encode_flat(texts_a, self.compute_device)
        emb_b = self.encoder.encode_flat(texts_b, self.compute_device)
        return (emb_a * emb_b).sum(dim=-1)

    def selection_regularizer(self, td: TensorDict, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        length_penalty = (actions >= 0).float().sum(dim=1) / max(1.0, float(actions.shape[1]))
        rows = [self.generator.rows[int(i)] for i in td["row_indices"].detach().cpu().tolist()]
        generic_scores = torch.zeros(actions.shape[0], dtype=torch.float32, device=actions.device)
        for bi, row in enumerate(rows):
            bad = 0
            total = 0
            for side in ("a", "b"):
                segments = row.segments_a if side == "a" else row.segments_b
                for idx in self._selected_indices(actions[bi], side):
                    if idx >= len(segments):
                        continue
                    total += 1
                    token = segments[idx].strip()
                    if token in GENERIC_WORDS:
                        bad += 1
            generic_scores[bi] = float(bad) / max(1, total)
        return length_penalty, generic_scores
