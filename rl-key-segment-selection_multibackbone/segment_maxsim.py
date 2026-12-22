"""Group globally selected candidates by frozen MVR character boundaries."""
import json
import os
from bisect import bisect_right
from functools import lru_cache

import numpy as np

from keyword_maxsim import KeywordTable, torch_maxsim


@lru_cache(maxsize=1)
def boundaries():
    with open(os.environ["MVR_BOUNDARIES"], encoding="utf8") as source:
        return json.load(source)


@lru_cache(maxsize=50000)
def membership(prompt, candidates):
    text = prompt.strip()
    cuts = boundaries()[text]
    cursor = 0
    groups = []
    for candidate in candidates:
        pieces = candidate.split()
        for index, piece in enumerate(pieces):
            start = text.index(piece, cursor)
            if index == 0:
                groups.append(bisect_right(cuts, start))
            cursor = start + len(piece)
    return groups


def grouped(prompt, candidates, indices):
    groups = membership(prompt, tuple(candidates))
    selected = sorted({index for index in indices if 0 <= index < len(groups)})
    parts = {}
    for index in selected or [0]:
        parts.setdefault(groups[index], []).append(candidates[index])
    return [" ".join(words) for words in parts.values()]


def score_groups(encoder, device, left, right):
    vectors, mask = encoder.encode_nested(left + right, device)
    size = len(left)
    return torch_maxsim(vectors[:size], vectors[size:], mask[:size], mask[size:])


class GroupTable(KeywordTable):
    """Keep stable text IDs while the encoder's bounded cache owns the vectors."""

    def __init__(self, rows, encode, cap):
        self.rows = rows
        self.encode = encode
        self.cap = cap
        self.index = {}
        self.texts = []
        for row in rows:
            self.register(row["prompt"])

    def register(self, text):
        if text not in self.index:
            self.index[text] = len(self.texts)
            self.texts.append(text)
        return self.index[text]

    def pack(self, i, choices):
        row = self.rows[i]
        output = np.full((len(choices), self.cap), -1, dtype=np.int64)
        for position, choice in enumerate(choices):
            units = grouped(row["prompt"], row["segments"], choice)
            output[position, :len(units)] = [self.register(unit) for unit in units]
        return output

    def __getitem__(self, indices):
        unique, inverse = np.unique(indices, return_inverse=True)
        vectors = self.encode([self.texts[index if index >= 0 else unique[-1]] for index in unique])
        return vectors[inverse.reshape(indices.shape)]

    @property
    def vectors(self):
        return self
