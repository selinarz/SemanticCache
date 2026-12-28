"""Whole-prompt BGE encoding with pointer actions over source token offsets."""
import re
from functools import lru_cache
from typing import NamedTuple

import torch
from torch.nn.utils.rnn import pad_sequence

from key_segment_utils import CURRENT_QUESTION_RE
from model import FrozenSegmentEncoder


# Single words from benchmarks.selector_tokenizer.STOPWORDS, with fillers
# added and negations retained. Never split a stop phrase into its parts.
STOP_WORDS = frozenset("""
a about above against all also although am among an and any anybody anyone anything are
as at be because been being below between both but by can could did do does during each
either else everybody everyone everything for from had has have he hence her here hers
herself him himself his how i if in indeed into is it its itself just kindly may me
might mine must my myself of on only or our ours ourselves over per please really shall
she should since so some somebody someone something such than that the their theirs them
themselves there these they this those though through thus to uh um under unless until
upon us very via was we well were what whatever when whenever where wherever whether
which whichever while who whoever whom whomever whose why will with would you your yours
yourself yourselves
""".split())
PROPER_SPELLINGS = {"US", "Will", "May"}
SCAFFOLD = re.compile(r"\[(?:当前问题|对话历史)\]|(?:^|\n)\s*(?:user|assistant)\s*[:：]", re.I)
WORD = re.compile(r"\w+")


def selectable_offsets(prompt):
    blocked = bytearray(len(prompt))
    for match in SCAFFOLD.finditer(prompt):
        blocked[match.start():match.end()] = bytes([1]) * len(match.group())
    for match in WORD.finditer(prompt):
        word = match.group()
        if word not in PROPER_SPELLINGS and word.casefold() in STOP_WORDS:
            blocked[match.start():match.end()] = bytes([1]) * len(word)
    return blocked


class Candidates(NamedTuple):
    ids: list[int]
    positions: list[int]
    offsets: list[tuple[int, int]]
    texts: list[str]
    question: list[bool]


class PromptTokenEncoder(FrozenSegmentEncoder):
    prompt_tokens = True

    def __init__(self, model_name_or_path, max_length=128):
        super().__init__(model_name_or_path, max_length)
        if not self.tokenizer.is_fast:
            raise ValueError("Prompt tokens require a fast tokenizer with character offsets")
        self.window = min(self.tokenizer.model_max_length, self.model.config.max_position_embeddings)
        self.tokenizer.truncation_side = "left"

    @lru_cache(maxsize=8192)
    def candidates(self, prompt):
        encoded = self.tokenizer(prompt, truncation=True, max_length=self.window,
                                 return_offsets_mapping=True, return_special_tokens_mask=True)
        matches = list(CURRENT_QUESTION_RE.finditer(prompt))
        boundary = matches[-1].end() if matches else 0
        offsets = encoded["offset_mapping"]
        valid = [i for i, (start, end) in enumerate(offsets)
                 if end > start and not encoded["special_tokens_mask"][i]]
        if not valid:
            raise ValueError("Prompt contains no selectable tokens")
        blocked = selectable_offsets(prompt)
        lexical = [i for i in valid if any(ch.isalnum() for ch in prompt[slice(*offsets[i])])]
        # Guarantee at least one action for filler-only or punctuation-only inputs.
        positions = [i for i in lexical if not blocked[offsets[i][0]]] or lexical or valid
        # A question made entirely of fillers still needs a selectable position.
        if boundary and not any(offsets[i][0] >= boundary for i in positions):
            question = [i for i in lexical if offsets[i][0] >= boundary]
            if question:
                positions = sorted(positions + question)
        spans = [offsets[i] for i in positions]
        return Candidates(encoded["input_ids"], positions, spans,
                          [prompt[a:b] for a, b in spans], [a >= boundary for a, b in spans])

    @torch.no_grad()
    def encode_prompts(self, prompts):
        batch = [self.candidates(p) for p in prompts]
        device = next(self.model.parameters()).device
        ids = pad_sequence([torch.tensor(c.ids) for c in batch], batch_first=True,
                           padding_value=self.tokenizer.pad_token_id).to(device)
        attention = torch.arange(ids.size(1), device=device)[None] < torch.tensor(
            [len(c.ids) for c in batch], device=device)[:, None]
        states = self.model(input_ids=ids, attention_mask=attention.long()).last_hidden_state
        positions = pad_sequence([torch.tensor(c.positions) for c in batch],
                                 batch_first=True, padding_value=-1).to(device)
        question = pad_sequence([torch.tensor(c.question) for c in batch], batch_first=True).to(device)
        mask = positions >= 0
        vectors = states[torch.arange(len(batch), device=device)[:, None], positions.clamp_min(0)]
        return vectors.masked_fill(~mask[..., None], 0), mask, question

    def render(self, prompt, indices, separator):
        offsets = self.candidates(prompt).offsets
        parts = []
        previous = -1
        for i in indices:
            start, end = offsets[i]
            if start == previous:
                parts[-1] += prompt[start:end]
            else:
                parts.append(prompt[start:end])
            previous = end
        return separator.join(parts)
