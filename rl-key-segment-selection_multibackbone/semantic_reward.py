"""Frozen BGE relevance between the current request and its generated summary."""
import re
import torch

@torch.no_grad()
def semantic_similarity(encoder, prompts, summaries, device):
    queries = [re.split(r"\[当前问题\]\s*[:：]\s*", p)[-1].strip() for p in prompts]
    source = encoder.encode_flat(queries, device)
    generated = encoder.encode_flat(summaries, device)
    return (source * generated).sum(dim=-1).clamp(-1, 1)


def add_semantic_switch(parser):
    import os
    parser.add_argument(
        "--semantic-reward", action="store_true",
        default=os.environ.get("SEMANTIC_REWARD", "1") == "1",
        help="Penalize summary similarity below 0.6 to the current question (weight 0.5).",
    )


def semantic_penalty(similarity):
    return 0.5 * (0.6 - similarity).clamp_min(0)
