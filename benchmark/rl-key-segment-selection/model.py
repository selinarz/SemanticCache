from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from transformers import AutoModel, AutoTokenizer


class FrozenSegmentEncoder(nn.Module):
    """Frozen BGE encoder. Each already-cut segment becomes one normalized vector."""

    def __init__(self, model_name_or_path: str, max_length: int = 128):
        super().__init__()
        local = __import__("os").path.isdir(model_name_or_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=local)
        self.model = AutoModel.from_pretrained(model_name_or_path, local_files_only=local)
        self.max_length = max_length
        self.embedding_dim = int(self.model.config.hidden_size)
        self.model.requires_grad_(False)
        self.model.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def encode_flat(self, texts: list[str], device: torch.device) -> torch.Tensor:#把一批字符串编码成向量 已经选完关键词之后，计算最终相似度
        model_device = next(self.model.parameters()).device
        tokens = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        ).to(model_device)
        output = self.model(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1).to(output.dtype)
        pooled = (output * mask).sum(1) / mask.sum(1).clamp_min(1.0)
        return F.normalize(pooled.float(), dim=-1)

    def encode_nested(
        self, nested: list[list[str]], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:#编码嵌套分段 每条样本 segment 数不同，所以要 padding。把所有候选词都编码出来，给 pointer network 选择。
        batch = len(nested)
        max_segments = max(len(x) for x in nested)
        model_device = next(self.model.parameters()).device
        flat = [segment for row in nested for segment in row]
        flat_embeddings = self.encode_flat(flat, model_device)
        embeddings = flat_embeddings.new_zeros(batch, max_segments, self.embedding_dim)
        mask = torch.zeros(batch, max_segments, dtype=torch.bool, device=model_device)
        cursor = 0
        for i, row in enumerate(nested):
            count = len(row)
            embeddings[i, :count] = flat_embeddings[cursor : cursor + count]
            mask[i, :count] = True
            cursor += count
        return embeddings, mask


@dataclass
class Selection:
    indices: torch.Tensor
    selected: torch.Tensor
    selected_mask: torch.Tensor
    log_likelihood: torch.Tensor #这次选择路径的 log 概率，用于 REINFORCE
    entropy: torch.Tensor
# pointer network 选择结果 indices为选中的下标

#关键词选择
class SegmentPointerPolicy(nn.Module):
    """Shared pointer policy that selects k segment indices without replacement."""

    def __init__(self, embedding_dim: int, hidden_dim: int = 256, layers: int = 2, heads: int = 4):
        super().__init__()
        self.project = nn.Linear(embedding_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=heads, dim_feedforward=hidden_dim * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.contextualizer = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.query = nn.GRUCell(embedding_dim, hidden_dim)
        self.start = nn.Parameter(torch.zeros(1, embedding_dim))
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.pointer_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.stop = nn.Linear(hidden_dim, 1)
        self.scale = hidden_dim ** -0.5

    def select(
        self, embeddings: torch.Tensor, valid_mask: torch.Tensor, max_k: int | None,
        greedy: bool, min_k: int = 1,
    ) -> Selection:
        batch, count, dim = embeddings.shape
        encoded = self.contextualizer(self.project(embeddings), src_key_padding_mask=~valid_mask)#候选 segment 经过 Transformer contextualizer 后的表示 [batch, count, hidden_dim]
        available = valid_mask.clone()
        state = encoded.masked_fill(~valid_mask.unsqueeze(-1), 0).sum(1)
        state = state / valid_mask.sum(1, keepdim=True).clamp_min(1)
        decoder_input = self.start.expand(batch, -1)
        chosen, logps, entropies = [], [], []
        # A fixed-size tensor is needed for batching, but the actual number of
        # selected segments is variable. Permit selecting every available
        # candidate so min_k=2 also works for a two-token prompt.
        max_steps = min(max_k if max_k is not None and max_k > 0 else count, count)
        max_steps = max(1, max_steps)
        min_steps = max(1, min(int(min_k), max_steps))
        required_steps = valid_mask.sum(-1).clamp(min=1, max=min_steps)
        selected_valid = torch.zeros(batch, max_steps, dtype=torch.bool, device=embeddings.device)#[batch, max_steps]
        for step in range(max_steps):
            state = self.query(decoder_input, state)#decoder input为上轮选中 segment 的 embedding。  state为当前解码器状态
            segment_logits = (self.key(encoded) * self.pointer_query(state).unsqueeze(1)).sum(-1) * self.scale
            stop_logit = self.stop(state).squeeze(-1)#判断当前是否应该停止选择
            # Append STOP as the final categorical action.
            logits = torch.cat([segment_logits, stop_logit[:, None]], dim=1)#
            logits[:, :count] = logits[:, :count].masked_fill(~available, torch.finfo(logits.dtype).min)#mask已经选过的
            # Before decoding step ``step``, exactly ``step`` segments have
            # already been selected. STOP is unavailable until min_k choices.
            # Samples in one padded batch may contain fewer than min_k valid
            # candidates. For them, STOP becomes legal after all valid words
            # have been selected, preventing an all-masked distribution.
            can_stop = step >= required_steps
            logits[:, count] = logits[:, count].masked_fill(~can_stop, torch.finfo(logits.dtype).min)
            distribution = Categorical(logits=logits)
            action = logits.argmax(-1) if greedy else distribution.sample()
            active = available.any(-1) & (selected_valid[:, :step].sum(-1) == step)
            is_stop = action == count
            choose_segment = active & ~is_stop
            index = torch.where(choose_segment, action.clamp_max(count - 1), torch.zeros_like(action))
            chosen.append(index)
            logps.append(torch.where(active, distribution.log_prob(action), torch.zeros_like(logits[:, 0])))
            entropies.append(torch.where(active, distribution.entropy(), torch.zeros_like(logits[:, 0])))
            decoder_input = embeddings.gather(1, index[:, None, None].expand(-1, 1, dim)).squeeze(1)
            old_available = available.gather(1, index[:, None]).squeeze(1)
            available.scatter_(1, index[:, None], torch.where(choose_segment, torch.zeros_like(old_available), old_available)[:, None])
            selected_valid[:, step] = choose_segment
        indices = torch.stack(chosen, 1)
        selected = embeddings.gather(1, indices.unsqueeze(-1).expand(-1, -1, dim))
        selected_mask = selected_valid
        return Selection(
            indices=indices,
            selected=selected,
            selected_mask=selected_mask,
            log_likelihood=torch.stack(logps, 1).sum(1),
            entropy=torch.stack(entropies, 1).sum(1),
        )


def symmetric_maxsim(a: Selection, b: Selection) -> torch.Tensor:
    similarity = torch.bmm(a.selected, b.selected.transpose(1, 2))
    valid = a.selected_mask.unsqueeze(2) & b.selected_mask.unsqueeze(1)
    similarity = similarity.masked_fill(~valid, torch.finfo(similarity.dtype).min)
    row = similarity.max(2).values.masked_fill(~a.selected_mask, 0)
    col = similarity.max(1).values.masked_fill(~b.selected_mask, 0)
    row_score = row.sum(1) / a.selected_mask.sum(1).clamp_min(1)
    col_score = col.sum(1) / b.selected_mask.sum(1).clamp_min(1)
    return 0.5 * (row_score + col_score)


class SigmoidCalibrator(nn.Module):
    def __init__(self, threshold: float = 0.5, gamma: float = 10.0):
        super().__init__()
        self.threshold = nn.Parameter(torch.tensor(float(threshold)))
        self.log_gamma = nn.Parameter(torch.tensor(float(gamma)).log())

    def forward(self, similarity: torch.Tensor) -> torch.Tensor:
        return self.log_gamma.exp() * (similarity - self.threshold)
