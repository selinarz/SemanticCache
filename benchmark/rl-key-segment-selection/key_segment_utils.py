from __future__ import annotations

import random

import numpy as np
import torch

from data import SegmentPair
from chinese_stopwords import KEY_SEGMENT_STOPWORDS


GENERIC_WORDS = KEY_SEGMENT_STOPWORDS | {
    "的",
    "地",
    "得",
    "了",
    "吗",
    "呢",
    "啊",
    "呀",
    "哦",
    "嗯",
    "哈",
    "您",
    "你好",
    "您好",
    "谢谢",
    "辛苦",
    "麻烦",
    "稍等",
    "请问",
    "可以",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_segment(text: str) -> str:
    text = str(text).strip()
    while text.startswith("[") and "]:" in text[:24]:
        text = text.split("]:", 1)[1].strip()
    return text


def clean_rows(
    rows: list[SegmentPair], *, remove_stopwords: bool = False
) -> list[SegmentPair]:
    def unique_in_order(values: list[str]) -> list[str]:
        # A set selector gains no information from selecting the same lexical
        # segment twice. Preserve first occurrence and original word order.
        return list(dict.fromkeys(values))

    cleaned: list[SegmentPair] = []
    for row in rows:
        segments_a = [clean_segment(x) for x in row.segments_a]
        segments_b = [clean_segment(x) for x in row.segments_b]
        segments_a = [x for x in segments_a if x]
        segments_b = [x for x in segments_b if x]
        if remove_stopwords:
            segments_a = [x for x in segments_a if x not in KEY_SEGMENT_STOPWORDS]
            segments_b = [x for x in segments_b if x not in KEY_SEGMENT_STOPWORDS]
        segments_a = unique_in_order(segments_a)
        segments_b = unique_in_order(segments_b)
        if not segments_a or not segments_b:
            continue
        cleaned.append(SegmentPair(segments_a, segments_b, row.correct, row.metadata))
    if not cleaned:
        raise ValueError("No usable rows after cleaning segments")
    return cleaned
