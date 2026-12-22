"""Score a frozen MVR model on fixed pairs or export prompt character boundaries."""
import argparse
import json
import math
from pathlib import Path

import torch
from tensordict import TensorDict

from AdaptedPointerNetworkPolicy import AdaptedPointerNetworkPolicy
from MaxSimEnv import MaxSimEnv
from MaxSimGenerator import MaxSimGenerator, _clean_prompt_text
from calibrator import SigmoidCalibrator
from embedding_model import EmbeddingModel


def load_model(checkpoint, limit, pairs, device):
    encoder = EmbeddingModel(device=device)
    generator = MaxSimGenerator(pairs=pairs, max_len=512, embedding_model=encoder, seed=42)
    env = MaxSimEnv(generator, max_segments=limit, embedding_model=encoder).to(device)
    policy = AdaptedPointerNetworkPolicy(
        env, embedding_dim=768, hidden_dim=768, max_segments=limit, policy_mode="separate",
        split_on_space=False, split_words_before=False, split_on_connectors=False,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    calibrator = SigmoidCalibrator()
    for name, module in [("policy", policy), ("calibrator", calibrator)]:
        prefix = name + "."
        module.load_state_dict({key[len(prefix):]: value for key, value in state.items()
                                if key.startswith(prefix)})
    return env, policy.to(device).eval(), calibrator.to(device).eval()


@torch.no_grad()
def validate(env, policy, calibrator, pairs, device):
    generator = MaxSimGenerator(pairs=pairs, max_len=512, embedding_model=env.reward_lm, seed=42)
    logits, labels = [], []
    for start in range(0, len(pairs), 8):
        batch = generator(batch_size=min(8, len(pairs) - start)).to(device)
        actions = torch.stack([
            policy.forward_single(batch, key_suffix=side, decode_type="greedy")["actions"]
            for side in ("a", "b")
        ], dim=-1)
        logits.append(calibrator.logits(env._get_reward(batch, actions)))
        labels.append(batch["correct"].float().flatten())
    predictions, targets = torch.cat(logits), torch.cat(labels)
    if len(targets) != 400 or targets.sum().item() != 200:
        raise ValueError("Expected 400 balanced validation pairs")
    loss = torch.nn.functional.binary_cross_entropy_with_logits(predictions, targets).item()
    if not math.isfinite(loss):
        raise ValueError("Invalid validation score")
    return dict(bce=loss, accuracy=((predictions >= 0) == targets.bool()).float().mean().item())


@torch.no_grad()
def export(env, policy, prompts, device):
    cuts = {}
    encoder = env.reward_lm
    truncated = 0
    for start in range(0, len(prompts), 16):
        originals = prompts[start:start + 16]
        texts = [_clean_prompt_text(text) for text in originals]
        tokens = encoder.tokenizer(texts, padding=True, truncation=True, max_length=512,
                                   return_offsets_mapping=True, return_tensors="pt")
        offsets = tokens.pop("offset_mapping")
        tokens = tokens.to(device)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            hidden = encoder.model(**tokens).last_hidden_state
        lengths = tokens.attention_mask.sum(1)
        batch = TensorDict(dict(token_embeddings=hidden.float(), input_ids=tokens.input_ids,
                                attention_mask=tokens.attention_mask.bool(), length=lengths),
                           batch_size=[len(texts)], device=device)
        actions = policy.forward_single(batch, decode_type="greedy")["actions"].tolist()
        for index, (text, pointers, length) in enumerate(zip(texts, actions, lengths.tolist())):
            origin = originals[index]
            shift = origin.index(text)
            ends = offsets[index, :, 1].tolist()
            truncated += int(length == 512 and ends[length - 2] < len(text))
            cuts[origin] = sorted({shift + ends[pos] for pos in pointers if 0 < pos < length - 2})
        if start % 1024 == 0:
            print("export", start, len(prompts))
    print("prompts", len(cuts), "tails beyond 512 tokens", truncated)
    return cuts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["score", "export", "test"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("limit", type=int)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prepared = args.data / "prepared"
    with (prepared / "validation_pairs_unique.jsonl").open() as source:
        pairs = [dict(sentence_1=row["prompt_a"], sentence_2=row["prompt_b"], correct=row["correct"])
                 for row in map(json.loads, source)]
    env, policy, calibrator = load_model(args.checkpoint, args.limit, pairs, device)
    if args.stage == "score":
        result = validate(env, policy, calibrator, pairs, device)
        result.update(checkpoint=str(args.checkpoint), max_segments=args.limit)
        print(result)
    else:
        if args.stage == "test":
            import pyarrow.parquet as pq
            path = args.data / "split_train10000_val200_seed42/test_idset_only.parquet"
            prompts = pq.read_table(path, columns=["prompt"])["prompt"].to_pylist()
        else:
            prompts = []
            for split in ("train", "validation"):
                with (prepared / f"{split}_segments.jsonl").open() as source:
                    prompts.extend(row["prompt"] for row in map(json.loads, source))
        result = export(env, policy, list(dict.fromkeys(text.strip() for text in prompts)), device)
    temp = args.output.with_suffix(".partial")
    temp.write_text(json.dumps(result, ensure_ascii=False))
    temp.replace(args.output)


if __name__ == "__main__":
    main()
