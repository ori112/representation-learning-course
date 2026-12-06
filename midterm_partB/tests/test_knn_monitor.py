"""Checks for the k-NN curve kept by KNNMonitor. Run from midterm_partB/:  uv run python tests/test_knn_monitor.py"""
import os
import sys
import tempfile

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from callbacks import KNNMonitor  # noqa: E402
from model import SimCLR  # noqa: E402


class ToyDataModule(pl.LightningDataModule):
    """The three loaders KNNMonitor and SimCLR use, on a few random images with 5 classes."""

    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        small = torch.rand(96, 3, 8, 8, generator=generator)
        images = torch.nn.functional.interpolate(small, size=64, mode="bilinear", align_corners=False)
        labels = torch.arange(96) % 5
        self.train_ds = TensorDataset(images[:64], labels[:64])
        self.val_ds = TensorDataset(images[64:], labels[64:])

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=16, shuffle=True, drop_last=True)

    def train_eval_dataloader(self):
        return DataLoader(self.train_ds, batch_size=16)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=16)


def trainer(callbacks, max_epochs):
    return pl.Trainer(accelerator="cpu", devices=1, logger=False, enable_progress_bar=False, enable_model_summary=False,
                      enable_checkpointing=any(isinstance(c, ModelCheckpoint) for c in callbacks),
                      max_epochs=max_epochs, callbacks=callbacks)


def test_best_epoch_logic():
    monitor = KNNMonitor()
    assert monitor.best() is None
    monitor.curve = [dict(epoch=5, top1_h=0.10), dict(epoch=10, top1_h=0.30), dict(epoch=15, top1_h=0.30), dict(epoch=20, top1_h=0.20)]
    assert monitor.best() == (10, 0.30), "the highest value wins and the earliest epoch wins a tie"
    print("ok  best() returns the highest k-NN, earliest epoch on a tie, None before any measurement")


def test_curve_follows_the_schedule_and_matches_the_logged_metric():
    torch.manual_seed(0)
    monitor = KNNMonitor(every_n_epochs=1, feature_layer="conv")
    t = trainer([monitor], max_epochs=3)
    t.fit(SimCLR(loss_name="nt_xent", temperature=0.1), datamodule=ToyDataModule())
    assert [entry["epoch"] for entry in monitor.curve] == [1, 2, 3]
    assert all({"epoch", "top1_h", "top1_bottleneck", "top1_conv"} <= set(entry) for entry in monitor.curve)
    assert all(entry["top1_h"] == entry["top1_conv"] for entry in monitor.curve), "h is the conv layer here"
    assert abs(monitor.curve[-1]["top1_h"] - t.callback_metrics["val_knn_top1"].item()) < 1e-6
    print("ok  one entry per epoch, h equals the chosen layer, the last entry equals the logged val_knn_top1")

    every_two = KNNMonitor(every_n_epochs=2)
    trainer([every_two], max_epochs=3).fit(SimCLR(), datamodule=ToyDataModule())
    assert [entry["epoch"] for entry in every_two.curve] == [2, 3], [entry["epoch"] for entry in every_two.curve]
    print("ok  every 2nd epoch is measured, and the last epoch (3) always is")


def test_sanity_check_is_not_recorded():
    monitor = KNNMonitor(every_n_epochs=1)
    trainer([monitor], max_epochs=1).fit(SimCLR(), datamodule=ToyDataModule())
    assert [entry["epoch"] for entry in monitor.curve] == [1], "the two sanity-check batches must not add an entry"
    print("ok  the pre-training sanity check adds no entry")


def test_state_round_trip_and_resume_keeps_the_whole_curve():
    monitor = KNNMonitor(every_n_epochs=1)
    monitor.curve = [dict(epoch=1, top1_h=0.1, top1_bottleneck=0.1, top1_conv=0.1)]
    fresh = KNNMonitor()
    fresh.load_state_dict(monitor.state_dict())
    assert fresh.curve == monitor.curve and fresh.curve is not monitor.curve
    print("ok  state_dict and load_state_dict round trip")

    with tempfile.TemporaryDirectory() as folder:
        torch.manual_seed(0)
        first = KNNMonitor(every_n_epochs=1)
        checkpoint = ModelCheckpoint(dirpath=folder, save_last=True, save_top_k=0)
        trainer([first, checkpoint], max_epochs=2).fit(SimCLR(), datamodule=ToyDataModule())
        assert [e["epoch"] for e in first.curve] == [1, 2]

        resumed = KNNMonitor(every_n_epochs=1)  # a fresh object, as after a Colab disconnect
        trainer([resumed], max_epochs=4).fit(SimCLR(), datamodule=ToyDataModule(), ckpt_path=os.path.join(folder, "last.ckpt"))
        assert [e["epoch"] for e in resumed.curve] == [1, 2, 3, 4], [e["epoch"] for e in resumed.curve]
        assert resumed.curve[:2] == first.curve, "the epochs before the disconnect must be restored exactly"
    print("ok  a run resumed from last.ckpt keeps epochs 1 and 2 and continues with 3 and 4")


if __name__ == "__main__":
    for test in (test_best_epoch_logic, test_curve_follows_the_schedule_and_matches_the_logged_metric,
                 test_sanity_check_is_not_recorded, test_state_round_trip_and_resume_keeps_the_whole_curve):
        print(f"\n== {test.__name__}")
        test()
    print("\nALL KNN MONITOR TESTS PASSED")
