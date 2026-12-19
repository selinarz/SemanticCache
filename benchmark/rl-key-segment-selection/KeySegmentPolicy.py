from __future__ import annotations

import torch
import torch.nn as nn

from model import SegmentPointerPolicy


class KeySegmentRL4COPolicy(nn.Module):
    """Policy adapter that exposes SegmentPointerPolicy through RL4CO's forward contract."""

    def __init__(
        self,
        embedding_dim: int,
        *,
        hidden_dim: int = 256,
        encoder_layers: int = 2,
        attention_heads: int = 4,
    ):
        super().__init__()
        self.selector = SegmentPointerPolicy(#初始化选择policy
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            layers=encoder_layers,
            heads=attention_heads,
        )

    @staticmethod
    def _pad_selection(indices: torch.Tensor, mask: torch.Tensor, steps: int) -> torch.Tensor:
        out = indices.new_full((indices.shape[0], steps), -1)
        usable = min(steps, indices.shape[1])
        fill = indices.new_full((indices.shape[0], usable), -1)
        out[:, :usable] = torch.where(mask[:, :usable], indices[:, :usable], fill)
        return out

    def forward(self, td, env=None, phase: str = "train", select_best: bool = False, **kwargs):
        if env is None:
            raise RuntimeError("KeySegmentRL4COPolicy requires env in forward(..., env=env)")
        greedy = bool(select_best or phase != "train" or kwargs.get("decode_type") == "greedy")
        max_k = None if int(env.max_k) <= 0 else int(env.max_k)
        min_k = max(1, int(getattr(env, "min_k", 1)))
        sel_a = self.selector.select(
            td["segment_embeddings_a"], td["segment_mask_a"],
            max_k=max_k, greedy=greedy, min_k=min_k,
        )
        sel_b = self.selector.select(
            td["segment_embeddings_b"], td["segment_mask_b"],
            max_k=max_k, greedy=greedy, min_k=min_k,
        )
        steps = int(env.action_steps)
        act_a = self._pad_selection(sel_a.indices, sel_a.selected_mask, steps)
        act_b = self._pad_selection(sel_b.indices, sel_b.selected_mask, steps)
        actions = torch.cat([act_a, act_b], dim=1)
        reward = env.get_reward(td, actions)
        log_likelihood = sel_a.log_likelihood + sel_b.log_likelihood
        entropy = sel_a.entropy + sel_b.entropy
        info = {
            "entropy": entropy.detach().mean(),
            "selected_count": (actions >= 0).float().sum(dim=1).detach().mean(),
        }
        return {
            "actions": actions,
            "log_likelihood": log_likelihood,
            "reward": reward,
            "entropy": entropy,
            "info": info,
        }
