from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, RichProgressBar
from lightning.pytorch.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from rl4co.utils.trainer import RL4COTrainer

from data import load_jsonl
from key_segment_utils import clean_rows, set_seed
from KeySegmentEnv import KeySegmentEnv
from KeySegmentGenerator import KeySegmentGenerator
from KeySegmentPolicy import KeySegmentRL4COPolicy
from KeySegmentREINFORCE import KeySegmentREINFORCE
from model import FrozenSegmentEncoder


def build_env(
    rows,
    encoder: FrozenSegmentEncoder,
    *,
    device: torch.device,
    seed: int,
    max_k: int,
    min_k: int,
    shuffle: bool,
) -> KeySegmentEnv:
    generator = KeySegmentGenerator(rows, encoder, device=device, seed=seed, shuffle=shuffle)
    env = KeySegmentEnv(generator, encoder=encoder, max_k=max_k, min_k=min_k, device=device)
    return env.to(device)


def dump_selected_examples(path: Path, env: KeySegmentEnv, model: KeySegmentREINFORCE, limit: int = 64) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        device = next(model.policy.parameters()).device
    except StopIteration:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env.to(device)
    if hasattr(env, "compute_device"):
        env.compute_device = torch.device(device)
    if hasattr(env, "generator"):
        env.generator.device = torch.device(device)
    if hasattr(env, "encoder"):
        env.encoder.to(device)
    dataset = env.dataset(min(limit, len(env.generator)), phase="test")
    loader = DataLoader(dataset, batch_size=min(16, len(dataset)), collate_fn=dataset.collate_fn)
    rows_out: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            td = env.reset(batch.to(device) if hasattr(batch, "to") else batch).to(device)
            out = model.policy(td, env, phase="test", select_best=True)
            actions = out["actions"]
            for bi, row_idx in enumerate(td["row_indices"].detach().cpu().tolist()):
                row = env.generator.rows[int(row_idx)]
                rows_out.append(
                    {
                        "row_index": int(row_idx),
                        "correct": float(row.correct),
                        "selected_a": env.selected_text(row, actions[bi], "a"),
                        "selected_b": env.selected_text(row, actions[bi], "b"),
                        "segments_a": row.segments_a,
                        "segments_b": row.segments_b,
                        "similarity": float(out["reward"][bi].detach().cpu().item()),
                    }
                )
                if len(rows_out) >= limit:
                    break
            if len(rows_out) >= limit:
                break
    with path.open("w", encoding="utf-8") as f:
        for item in rows_out:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train key segment selector with RL4CO REINFORCE.")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--validation-jsonl", required=True)
    parser.add_argument("--test-jsonl")
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-k", type=int, default=0, help="0 means variable, up to n-1 segments.")
    parser.add_argument("--min-k", type=int, default=1, help="Minimum words selected before STOP is allowed.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--encoder-layers", type=int, default=2)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--max-segment-length", type=int, default=128)
    parser.add_argument("--reward-mode", choices=["cal_only", "signed_similarity", "signed_similarity_plus_cal"], default="cal_only")
    parser.add_argument("--alpha-cal-reward", type=float, default=0.1)
    parser.add_argument("--beta-cal-loss", type=float, default=1.0)
    parser.add_argument("--selection-length-penalty", type=float, default=0.0)
    parser.add_argument("--generic-word-penalty", type=float, default=0.0)
    parser.add_argument(
        "--selection-count-target", type=int, default=0,
        help="Soft target selected words per prompt; 0 disables the target.",
    )
    parser.add_argument(
        "--selection-count-target-ratio", type=float, default=0.0,
        help=(
            "Soft target as a fraction of available candidate words, e.g. 0.3. "
            "The per-sample target is ceil(candidate_count * ratio); 0 disables it."
        ),
    )
    parser.add_argument(
        "--early-stop-penalty", type=float, default=0.0,
        help="Reward penalty coefficient for selecting fewer words than --selection-count-target.",
    )
    parser.add_argument(
        "--entropy-weight", type=float, default=0.0,
        help="Entropy regularization coefficient; positive values discourage early policy collapse.",
    )
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--tensorboard-dir")
    parser.add_argument(
        "--filter-stopwords-on-load",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Apply the current chinese_stopwords.py list while loading JSONL. "
            "This also protects against stale JSONL files generated with an older stopword list. "
            "Enabled by default; use --no-filter-stopwords-on-load to disable."
        ),
    )
    parser.add_argument("--save-selected-limit", type=int, default=64)
    parser.add_argument(
        "--selection-example-limit", type=int, default=0,
        help="Print and save this many key-selection examples per train/val epoch; 0 disables it.",
    )
    parser.add_argument(
        "--selection-example-every-n-epochs", type=int, default=1,
        help="Print selection examples every N epochs (default: 1).",
    )
    parser.add_argument(
        "--selection-example-log",
        help="JSONL output path; default: OUTPUT_DIR/training_selection_examples.jsonl.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.min_k < 1:
        raise ValueError("--min-k must be >= 1")
    if args.max_k > 0 and args.min_k > args.max_k:
        raise ValueError("--min-k cannot be greater than --max-k")
    if args.entropy_weight < 0:
        raise ValueError("--entropy-weight must be >= 0")
    if args.selection_count_target < 0:
        raise ValueError("--selection-count-target must be >= 0")
    if args.max_k > 0 and args.selection_count_target > args.max_k:
        raise ValueError("--selection-count-target cannot exceed --max-k")
    if not 0.0 <= args.selection_count_target_ratio <= 1.0:
        raise ValueError("--selection-count-target-ratio must be in [0, 1]")
    if args.selection_count_target > 0 and args.selection_count_target_ratio > 0.0:
        raise ValueError(
            "Use either --selection-count-target or --selection-count-target-ratio, not both"
        )
    if args.early_stop_penalty < 0:
        raise ValueError("--early-stop-penalty must be >= 0")
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selection_example_log = (
        Path(args.selection_example_log)
        if args.selection_example_log
        else output_dir / "training_selection_examples.jsonl"
    )

    def load_and_clean(path: str, split: str):
        raw_rows = load_jsonl(path)
        raw_segments = sum(
            len(row.segments_a) + len(row.segments_b) for row in raw_rows
        )
        cleaned_rows = clean_rows(
            raw_rows, remove_stopwords=args.filter_stopwords_on_load
        )
        cleaned_segments = sum(
            len(row.segments_a) + len(row.segments_b) for row in cleaned_rows
        )
        print(
            f"[{split}] stopword_filter={args.filter_stopwords_on_load} "
            f"rows={len(raw_rows)}->{len(cleaned_rows)} "
            f"segments={raw_segments}->{cleaned_segments} "
            f"removed_segments={raw_segments - cleaned_segments}"
        )
        return cleaned_rows

    train_rows = load_and_clean(args.train_jsonl, "train")
    val_rows = load_and_clean(args.validation_jsonl, "validation")
    test_rows = load_and_clean(args.test_jsonl, "test") if args.test_jsonl else []

    encoder = FrozenSegmentEncoder(args.embedding_model, max_length=args.max_segment_length).to(device)
    train_env = build_env(train_rows, encoder, device=device, seed=args.seed, max_k=args.max_k, min_k=args.min_k, shuffle=True)
    val_env = build_env(val_rows, encoder, device=device, seed=args.seed + 1, max_k=args.max_k, min_k=args.min_k, shuffle=False)
    test_env = build_env(test_rows, encoder, device=device, seed=args.seed + 2, max_k=args.max_k, min_k=args.min_k, shuffle=False) if test_rows else None

    policy = KeySegmentRL4COPolicy(
        embedding_dim=encoder.embedding_dim,
        hidden_dim=args.hidden_dim,
        encoder_layers=args.encoder_layers,
        attention_heads=args.attention_heads,
    )
    model = KeySegmentREINFORCE(
        env=train_env,
        val_env=val_env,
        test_env=test_env,
        policy=policy,
        baseline="rollout",
        train_data_size=len(train_rows),
        val_data_size=len(val_rows),
        batch_size=args.batch_size,
        dataloader_num_workers=args.num_workers,
        optimizer_kwargs={"lr": args.lr, "weight_decay": args.weight_decay},
        reward_mode=args.reward_mode,
        alpha_cal_reward=args.alpha_cal_reward,
        beta_cal_loss=args.beta_cal_loss,
        selection_length_penalty=args.selection_length_penalty,
        generic_word_penalty=args.generic_word_penalty,
        selection_count_target=args.selection_count_target,
        selection_count_target_ratio=args.selection_count_target_ratio,
        early_stop_penalty=args.early_stop_penalty,
        entropy_weight=args.entropy_weight,
        selection_example_limit=args.selection_example_limit,
        selection_example_every_n_epochs=args.selection_example_every_n_epochs,
        selection_example_log_path=selection_example_log,
    )
    model.strict_loading = False

    val_dataset = val_env.dataset(len(val_rows), phase="val")
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=val_dataset.collate_fn,
    )

    tb_dir = Path(args.tensorboard_dir) if args.tensorboard_dir else output_dir / "tensorboard"
    logger = TensorBoardLogger(str(tb_dir), name="key_segment_rl4co")
    checkpoint = ModelCheckpoint(
        dirpath=str(output_dir),
        filename="{epoch}-{step}-{val_reward:.4f}",
        monitor="val/reward",
        mode="max",
        save_top_k=1,
        save_last=True,
    )
    early_stop = EarlyStopping(monitor="val/reward", mode="max", patience=args.patience)
    trainer = RL4COTrainer(
        max_epochs=args.epochs,
        accelerator="gpu" if device.type == "cuda" else "cpu",
        devices=1,
        logger=logger,
        callbacks=[checkpoint, early_stop, RichProgressBar()],
        num_sanity_val_steps=1,
    )

    print(f"train={len(train_rows)} validation={len(val_rows)} test={len(test_rows)}")
    print(f"output_dir={output_dir}")
    print(f"tensorboard={tb_dir}")
    if args.selection_example_limit > 0:
        print(
            f"selection_examples={selection_example_log} "
            f"limit_per_phase_epoch={args.selection_example_limit} "
            f"every_n_epochs={args.selection_example_every_n_epochs}"
        )
    trainer.fit(model, val_dataloaders=val_loader)

    if test_env is not None:
        test_dataset = test_env.dataset(len(test_rows), phase="test")
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            collate_fn=test_dataset.collate_fn,
        )
        trainer.test(model, dataloaders=test_loader)
        dump_selected_examples(output_dir / "selected_segments_rl4co.jsonl", test_env, model, args.save_selected_limit)


if __name__ == "__main__":
    main()
