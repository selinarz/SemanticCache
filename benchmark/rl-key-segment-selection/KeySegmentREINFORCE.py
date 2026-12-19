from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tensordict.tensordict import TensorDict

from rl4co.models.rl import REINFORCE

from model import SigmoidCalibrator


class KeySegmentREINFORCE(REINFORCE):
    """RL4CO REINFORCE with BCE calibration reward and optional selection penalties."""

    def __init__(self, *args, **kwargs):
        val_env = kwargs.pop("val_env", None)
        test_env = kwargs.pop("test_env", None)
        reward_mode = str(kwargs.pop("reward_mode", "cal_only")).lower().strip()
        alpha_cal_reward = float(kwargs.pop("alpha_cal_reward", 0.1))
        beta_cal_loss = float(kwargs.pop("beta_cal_loss", 1.0))
        selection_length_penalty = float(kwargs.pop("selection_length_penalty", 0.0))
        generic_word_penalty = float(kwargs.pop("generic_word_penalty", 0.0))
        selection_count_target = int(kwargs.pop("selection_count_target", 0))
        selection_count_target_ratio = float(kwargs.pop("selection_count_target_ratio", 0.0))
        early_stop_penalty = float(kwargs.pop("early_stop_penalty", 0.0))
        entropy_weight = float(kwargs.pop("entropy_weight", 0.0))
        selection_example_limit = int(kwargs.pop("selection_example_limit", 0))
        selection_example_every_n_epochs = int(kwargs.pop("selection_example_every_n_epochs", 1))
        selection_example_log_path = kwargs.pop("selection_example_log_path", None)
        super().__init__(*args, **kwargs)
        # Do not register validation/test environments as Lightning submodules.
        # They are dataset/evaluation helpers, not trainable model components.
        object.__setattr__(self, "val_env", val_env)
        object.__setattr__(self, "test_env", test_env)
        self.reward_mode = reward_mode
        self.alpha_cal_reward = alpha_cal_reward
        self.beta_cal_loss = beta_cal_loss
        self.selection_length_penalty = selection_length_penalty
        self.generic_word_penalty = generic_word_penalty
        self.selection_count_target = selection_count_target
        self.selection_count_target_ratio = selection_count_target_ratio
        self.early_stop_penalty = early_stop_penalty
        self.entropy_weight = entropy_weight
        self.selection_example_limit = max(0, selection_example_limit)
        self.selection_example_every_n_epochs = max(1, selection_example_every_n_epochs)
        self.selection_example_log_path = (
            Path(selection_example_log_path) if selection_example_log_path else None
        )
        self._selection_example_counts: dict[tuple[str, int], int] = {}
        self.calibrator = SigmoidCalibrator(threshold=0.5, gamma=10.0)

    def setup(self, stage: str | None = None):
        super().setup(stage)
        device = getattr(self, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        for env in [self.env, self.val_env, self.test_env]:
            if env is None:
                continue
            env.to(device)
            if hasattr(env, "encoder"):
                env.encoder.to(device)
            if hasattr(env, "generator"):
                env.generator.device = torch.device(device)
            if hasattr(env, "compute_device"):
                env.compute_device = torch.device(device)

    def _phase_env(self, phase: str):
        if phase == "val" and self.val_env is not None:
            return self.val_env
        if phase == "test" and self.test_env is not None:
            return self.test_env
        return self.env

    def _maybe_log_selection_examples(
        self, td: TensorDict, policy_out: dict[str, Any], env, phase: str
    ) -> None:
        """Print and persist a few selected-key examples per phase and epoch."""
        if self.selection_example_limit <= 0 or phase not in {"train", "val"}:
            return
        trainer = getattr(self, "trainer", None)
        if trainer is not None and getattr(trainer, "sanity_checking", False):
            return
        if trainer is not None and not getattr(trainer, "is_global_zero", True):
            return
        epoch = int(getattr(self, "current_epoch", 0))
        if epoch % self.selection_example_every_n_epochs != 0:
            return
        key = (phase, epoch)
        already = self._selection_example_counts.get(key, 0)
        remaining = self.selection_example_limit - already
        if remaining <= 0:
            return

        row_indices = td["row_indices"].detach().cpu().tolist()
        similarities = policy_out["reward"].detach().reshape(-1).cpu().tolist()
        actions = policy_out["actions"].detach()
        count = min(remaining, len(row_indices))
        records = []
        with torch.no_grad():
            logits = self.calibrator(policy_out["reward"].detach().reshape(-1))
            probabilities = torch.sigmoid(logits).cpu().tolist()
        for batch_index in range(count):
            row_index = int(row_indices[batch_index])
            row = env.generator.rows[row_index]
            selected_a = env.selected_text(row, actions[batch_index], "a")
            selected_b = env.selected_text(row, actions[batch_index], "b")
            metadata = dict(row.metadata or {})
            record = {
                "epoch": epoch + 1,
                "phase": phase,
                "decode": "sample" if phase == "train" else "greedy",
                "row_index": row_index,
                "correct": int(row.correct),
                "id_a": metadata.get("id_a"),
                "id_b": metadata.get("id_b"),
                "prompt_a": metadata.get("prompt_a", " ".join(row.segments_a)),
                "prompt_b": metadata.get("prompt_b", " ".join(row.segments_b)),
                "segments_a": row.segments_a,
                "segments_b": row.segments_b,
                "selected_a": selected_a.splitlines(),
                "selected_b": selected_b.splitlines(),
                "selected_text_a": selected_a,
                "selected_text_b": selected_b,
                "similarity": float(similarities[batch_index]),
                "match_probability": float(probabilities[batch_index]),
                "negative_sampling": metadata.get("negative_sampling"),
                "negative_id_scope": metadata.get("negative_id_scope"),
                "mining_similarity": metadata.get("mining_similarity"),
            }
            records.append(record)
            message = "[key-selection-example] " + json.dumps(record, ensure_ascii=False)
            try:
                self.print(message)
            except Exception:
                print(message, flush=True)

        if records and self.selection_example_log_path is not None:
            self.selection_example_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.selection_example_log_path.open("a", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._selection_example_counts[key] = already + len(records)

    def _log_selection_metrics(
        self, td: TensorDict, policy_out: dict[str, Any], env, phase: str
    ) -> None:
        """Log policy entropy and selected/unique keyword counts."""
        actions = policy_out["actions"]
        steps = int(env.action_steps)
        count_a = (actions[:, :steps] >= 0).float().sum(dim=1)
        count_b = (actions[:, steps:2 * steps] >= 0).float().sum(dim=1)
        average_count = (count_a + count_b) * 0.5

        rows = [
            env.generator.rows[int(index)]
            for index in td["row_indices"].detach().cpu().tolist()
        ]
        unique_a = []
        unique_b = []
        for batch_index, row in enumerate(rows):
            for side, destination in (("a", unique_a), ("b", unique_b)):
                segments = row.segments_a if side == "a" else row.segments_b
                indexes = env._selected_indices(actions[batch_index], side)
                unique = {
                    segments[index].strip().casefold()
                    for index in indexes
                    if index < len(segments) and segments[index].strip()
                }
                destination.append(float(len(unique)))
        unique_a_tensor = torch.tensor(unique_a, dtype=torch.float32, device=actions.device)
        unique_b_tensor = torch.tensor(unique_b, dtype=torch.float32, device=actions.device)
        unique_average = (unique_a_tensor + unique_b_tensor) * 0.5
        entropy = policy_out["entropy"].detach().mean()
        batch_size = int(actions.shape[0])
        is_train = phase == "train"
        try:
            self.log(f"{phase}/entropy", entropy, on_step=is_train, on_epoch=True,
                     prog_bar=False, batch_size=batch_size)
            self.log(f"{phase}/selected_count_a", count_a.mean(), on_step=is_train, on_epoch=True,
                     prog_bar=False, batch_size=batch_size)
            self.log(f"{phase}/selected_count_b", count_b.mean(), on_step=is_train, on_epoch=True,
                     prog_bar=False, batch_size=batch_size)
            self.log(f"{phase}/selected_count", average_count.mean(), on_step=is_train, on_epoch=True,
                     prog_bar=True, batch_size=batch_size)
            self.log(f"{phase}/unique_selected_count_a", unique_a_tensor.mean(), on_step=is_train,
                     on_epoch=True, prog_bar=False, batch_size=batch_size)
            self.log(f"{phase}/unique_selected_count_b", unique_b_tensor.mean(), on_step=is_train,
                     on_epoch=True, prog_bar=False, batch_size=batch_size)
            self.log(f"{phase}/unique_selected_count", unique_average.mean(), on_step=is_train,
                     on_epoch=True, prog_bar=False, batch_size=batch_size)
        except Exception:
            pass

    def _selection_count_shortfall(
        self, td: TensorDict, actions: torch.Tensor, env
    ) -> torch.Tensor:
        """Return per-sample soft penalty for stopping below the target count.

        The target is applied independently to the two prompts and clipped to
        each prompt's available candidate count, so genuinely short prompts
        are not penalized for being unable to reach the configured target.
        """
        if self.selection_count_target <= 0 and self.selection_count_target_ratio <= 0.0:
            return torch.zeros(actions.shape[0], device=actions.device)
        steps = int(env.action_steps)
        selected_a = (actions[:, :steps] >= 0).float().sum(dim=1)
        selected_b = (actions[:, steps:2 * steps] >= 0).float().sum(dim=1)
        available_a = td["segment_mask_a"].float().sum(dim=1).to(actions.device)
        available_b = td["segment_mask_b"].float().sum(dim=1).to(actions.device)
        if self.selection_count_target_ratio > 0.0:
            # ceil enforces "at least this fraction": 30% of 11 candidates
            # requires 4 selections rather than silently rounding down to 3.
            target_a = torch.ceil(available_a * self.selection_count_target_ratio)
            target_b = torch.ceil(available_b * self.selection_count_target_ratio)
        else:
            target_a = torch.full_like(available_a, float(self.selection_count_target))
            target_b = torch.full_like(available_b, float(self.selection_count_target))
        # A target above max_k is unreachable. Cap it at the actual number of
        # actions available to the policy while retaining the requested ratio
        # whenever max_k permits it.
        reachable_a = torch.minimum(available_a, torch.full_like(available_a, float(steps)))
        reachable_b = torch.minimum(available_b, torch.full_like(available_b, float(steps)))
        target_a = torch.minimum(target_a, reachable_a).clamp_min(1.0)
        target_b = torch.minimum(target_b, reachable_b).clamp_min(1.0)
        shortfall_a = (target_a - selected_a).clamp_min(0.0) / target_a
        shortfall_b = (target_b - selected_b).clamp_min(0.0) / target_b
        return 0.5 * (shortfall_a + shortfall_b)

    def _shape_reward(
        self, td: TensorDict, policy_out: dict[str, Any], env=None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        used_env = env if env is not None else self.env
        sim = policy_out["reward"].reshape(-1)
        labels = td["correct"].float().reshape(-1).to(sim.device)
        logits = self.calibrator(sim.detach())
        bce_per = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        cal_reward = -bce_per.detach()
        sign = 2.0 * (labels >= 0.5).float() - 1.0
        signed_sim = sim * sign
        if self.reward_mode == "signed_similarity":
            shaped = signed_sim
        elif self.reward_mode == "signed_similarity_plus_cal":
            shaped = signed_sim + self.alpha_cal_reward * cal_reward
        else:
            shaped = cal_reward
        if self.selection_length_penalty > 0.0 or self.generic_word_penalty > 0.0:
            length_penalty, generic_penalty = used_env.selection_regularizer(td, policy_out["actions"])
            shaped = shaped - self.selection_length_penalty * length_penalty.to(shaped.device)
            shaped = shaped - self.generic_word_penalty * generic_penalty.to(shaped.device)
        shortfall = self._selection_count_shortfall(td, policy_out["actions"], used_env)
        target_enabled = (
            self.selection_count_target > 0 or self.selection_count_target_ratio > 0.0
        )
        if self.early_stop_penalty > 0.0 and target_enabled:
            shaped = shaped - self.early_stop_penalty * shortfall.to(shaped.device)
        return shaped.reshape_as(policy_out["reward"]), bce_per.mean(), shortfall

    def shared_step(self, batch, batch_idx: int, phase: str, dataloader_idx: int | None = None):#rl4co每个step调用这个
        env = self._phase_env(phase)
        td = env.reset(batch)
        out = self.policy(td, env, phase=phase, select_best=phase != "train")
        self._maybe_log_selection_examples(td, out, env, phase)
        self._log_selection_metrics(td, out, env, phase)
        if phase == "train":
            out = self.calculate_loss(td, batch, out)
        else:
            shaped, bce, shortfall = self._shape_reward(td, out, env=env)
            out["reward"] = shaped
            out["bce"] = bce.detach()
            out["early_stop_shortfall"] = shortfall.detach().mean()
        metrics = self.log_metrics(out, phase, dataloader_idx=dataloader_idx)
        return {"loss": out.get("loss", None), **metrics}

    def calculate_loss(self, td, batch, policy_out: dict, reward=None, log_likelihood=None):
        shaped_reward, bce_loss, shortfall = self._shape_reward(td, policy_out, env=self.env)
        entropy_mean = policy_out["entropy"].mean()
        out = super().calculate_loss(
            td,
            batch,
            policy_out,
            reward=shaped_reward,
            log_likelihood=policy_out.get("log_likelihood", log_likelihood),
        )
        if isinstance(out, dict):
            out["loss"] = (
                out.get("loss", torch.tensor(0.0, device=bce_loss.device))
                + self.beta_cal_loss * bce_loss
                - self.entropy_weight * entropy_mean
            )
            out["bce"] = bce_loss.detach()
            out["entropy_regularization"] = entropy_mean.detach()
            out["reward_raw"] = policy_out["reward"].detach().mean()
            out["reward_shaped"] = shaped_reward.detach().mean()
            out["early_stop_shortfall"] = shortfall.detach().mean()
        try:
            self.log("train/bce", bce_loss.detach(), on_step=True, on_epoch=True, prog_bar=False)
            self.log("train/reward_raw", policy_out["reward"].detach().mean(), on_step=True, on_epoch=True, prog_bar=False)
            self.log("train/reward_shaped", shaped_reward.detach().mean(), on_step=True, on_epoch=True, prog_bar=True)
            self.log("train/entropy_regularization", entropy_mean.detach(), on_step=True, on_epoch=True, prog_bar=False)
            self.log("train/entropy_bonus", (self.entropy_weight * entropy_mean).detach(), on_step=True, on_epoch=True, prog_bar=False)
            self.log("train/early_stop_shortfall", shortfall.detach().mean(), on_step=True, on_epoch=True, prog_bar=False)
            self.log(
                "train/early_stop_penalty",
                (self.early_stop_penalty * shortfall.detach().mean()),
                on_step=True, on_epoch=True, prog_bar=False,
            )
            self.log("calibrator/threshold", self.calibrator.threshold.detach(), on_step=False, on_epoch=True)
            self.log("calibrator/gamma", self.calibrator.log_gamma.exp().detach(), on_step=False, on_epoch=True)
        except Exception:
            pass
        return out
