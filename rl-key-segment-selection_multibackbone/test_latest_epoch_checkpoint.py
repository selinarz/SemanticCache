"""Exercise old-checkpoint migration and independent best/last saves on CPU."""
import tempfile
import unittest
from pathlib import Path

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

from train_generation_augmented_selector_rl import QualityGatedCheckpoint
from train_key_segment_selector_rl4co import LatestEpochCheckpoint


class TinyPolicy(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)

    def training_step(self, batch, batch_idx):
        return self.layer(batch).square().mean()

    def validation_step(self, batch, batch_idx):
        self.summary_quality_ok = self.current_epoch == 0
        self.log("val/reward", -float(self.current_epoch))

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters())


class CheckpointTest(unittest.TestCase):
    def test_resume_with_declining_reward(self):
        loader = DataLoader(torch.ones(2, 1))
        for kind in (ModelCheckpoint, QualityGatedCheckpoint):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)

                def saved_epoch(name):
                    state = torch.load(root / name, map_location="cpu", weights_only=False)
                    self.assertTrue(state["optimizer_states"][0]["state"])
                    self.assertEqual(state["global_step"], 2 * (state["epoch"] + 1))
                    return state["epoch"] + 1

                for end in (1, 3, 4):
                    # Start with the legacy callback, then resume twice.
                    callbacks = [kind(dirpath=tmp, filename="best", monitor="val/reward",
                                      mode="max", save_top_k=1, save_last=end == 1,
                                      enable_version_counter=False)]
                    if end > 1:
                        callbacks.append(LatestEpochCheckpoint(root, archive_interval=2))
                    trainer = pl.Trainer(
                        accelerator="cpu", max_epochs=end, callbacks=callbacks,
                        enable_progress_bar=False, enable_model_summary=False,
                        logger=False, num_sanity_val_steps=0,
                    )
                    trainer.fit(TinyPolicy(), loader, loader,
                                ckpt_path=str(root / "last.ckpt") if end > 1 else None)
                    self.assertEqual(saved_epoch("last.ckpt"), end)
                    self.assertEqual(saved_epoch("best.ckpt"), 1)
                    if end > 1:
                        self.assertEqual(saved_epoch("epoch_checkpoints/epoch_2.ckpt"), 2)
