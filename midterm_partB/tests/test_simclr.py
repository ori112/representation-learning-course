"""Checks for the SimCLR module. Run from midterm_partB/:  uv run python tests/test_simclr.py

Uses small random image sets so it runs on a laptop CPU in about a minute. The GPU, 16-bit
precision and real data are covered by the Colab timing run, not here.
"""
import math
import os
import sys

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from losses import contrastive_loss  # noqa: E402
from collapse_metrics import collapse_report  # noqa: E402
from model import VALIDATION_VIEW_SEED, SimCLR  # noqa: E402

# Values are chosen to differ from the module defaults (temperature 0.07, margin 0.2) and from each other,
# so a hardcoded or ignored parameter cannot pass by coincidence.
LOSS_SETTINGS = [
    dict(loss_name="nt_xent", temperature=0.1),
    dict(loss_name="nt_logistic", temperature=0.1, semi_hard=False),
    dict(loss_name="nt_logistic", temperature=0.1, semi_hard=True),
    dict(loss_name="triplet", margin=0.3, semi_hard=False),
    dict(loss_name="triplet", margin=0.3, semi_hard=True),
]


def toy_images(n=64, seed=0):
    """n random smooth-ish colour images in [0, 1] with labels, standing in for Tiny-ImageNet."""
    generator = torch.Generator().manual_seed(seed)
    small = torch.rand(n, 3, 8, 8, generator=generator)
    images = torch.nn.functional.interpolate(small, size=64, mode="bilinear", align_corners=False)
    return images.clamp(0, 1), torch.randint(0, 5, (n,), generator=generator)


def quiet_trainer(**kwargs):
    return pl.Trainer(accelerator="cpu", devices=1, logger=False, enable_checkpointing=False, enable_progress_bar=False,
                      enable_model_summary=False, **kwargs)


def test_training_step_gives_a_finite_loss_and_trains_encoder_and_projector():
    images, labels = toy_images(32)
    for settings in LOSS_SETTINGS:
        torch.manual_seed(0)
        model = SimCLR(**settings)
        loss = model.training_step((images, labels), 0)
        assert loss.ndim == 0 and torch.isfinite(loss), settings
        loss.backward()
        for part in (model.encoder, model.projector):
            gradient = sum(p.grad.abs().sum().item() for p in part.parameters() if p.grad is not None)
            assert gradient > 0, f"{settings}: no gradient reaches {type(part).__name__}"
    print("ok  all 5 loss settings give a finite loss, and gradients reach the encoder and the projector")


def test_labels_are_ignored_and_views_are_random():
    images, labels = toy_images(32)
    model = SimCLR(loss_name="nt_xent", temperature=0.1)
    torch.manual_seed(3)
    first = model.training_step((images, labels), 0)
    torch.manual_seed(3)
    second = model.training_step((images, (labels + 1) % 5), 0)
    assert float(first) == float(second), "the loss must not depend on the labels"
    view1, view2 = model.two_views(images)
    assert (view1 != view2).any() and view1.requires_grad is False
    print("ok  the labels do not change the loss, the two views differ and carry no gradient")


def test_loss_goes_down_when_training():
    """A real learning signal. With flip as the only augmentation the task is easy: the loss must fall far
    below its chance level ln(2N - 1) = 4.84 within 60 Adam steps. (With the full SimCLR recipe on random
    noise images the loss stays at chance for hundreds of steps, which says the toy data is too hard,
    not that training is broken. On real images the default recipe falls steadily, checked separately.)"""
    images, labels = toy_images(64)
    torch.manual_seed(0)
    model = SimCLR(loss_name="nt_xent", temperature=0.2, learning_rate=1e-3, augmentations=("flip",))
    optimizer = model.configure_optimizers()
    losses = []
    for _ in range(60):
        optimizer.zero_grad()
        loss = model.training_step((images, labels), 0)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    start, end = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
    assert end < start - 1.5 and end < 2.0, f"loss did not fall enough: {start:.3f} -> {end:.3f}"
    print(f"ok  NT-Xent loss falls from {start:.3f} to {end:.3f} in 60 steps (chance is 4.84)")


def test_training_step_wires_views_and_loss_parameters_correctly():
    """Record what training_step embeds, then recompute its loss from the recorded embeddings.

    Checks that two different augmented views are embedded, that the loss uses both of them, and
    that the temperature, margin and semi-hard flag reach the loss. The expected value is built
    here from explicit numbers (the module defaults are temperature 0.07 and margin 0.2), not by
    reading the module's own hyperparameters back.
    """
    images, labels = toy_images(16)
    for settings in LOSS_SETTINGS:
        model = SimCLR(**settings)
        inputs, projections = [], []
        original_embed = model.embed

        def recording_embed(views, _original=original_embed, _inputs=inputs, _projections=projections):
            h, z = _original(views)
            _inputs.append(views.clone())
            _projections.append(z.detach().clone())
            return h, z
        model.embed = recording_embed
        torch.manual_seed(2)
        loss = model.training_step((images, labels), 0)
        assert len(inputs) == 2 and (inputs[0] != inputs[1]).any(), "two different augmented views must be embedded"
        assert not torch.equal(inputs[0], images) and not torch.equal(inputs[1], images), "views must be augmented"
        expected = contrastive_loss(settings["loss_name"], projections[0], projections[1],
                                    temperature=settings.get("temperature", 0.07), margin=settings.get("margin", 0.2),
                                    semi_hard=settings.get("semi_hard", False))
        assert abs(loss.item() - expected.item()) < 1e-6, f"{settings}: {loss.item()} vs {expected.item()}"
    print("ok  training_step embeds two different augmented views and the loss matches an independent recomputation (5 settings)")


def test_validation_logs_the_collapse_metrics_and_is_deterministic():
    images, labels = toy_images(48)
    loader = DataLoader(TensorDataset(images, labels), batch_size=16)
    torch.manual_seed(0)
    model = SimCLR(loss_name="nt_xent", temperature=0.1)
    results = []
    for _ in range(2):
        trainer = quiet_trainer()
        trainer.validate(model, dataloaders=loader, verbose=False)
        results.append({k: v.item() for k, v in trainer.callback_metrics.items()})
    wanted = {"val_loss", "val_alignment", "val_uniformity", "val_dim_std_mean", "val_dim_std_min",
              "val_dim_std_reference", "val_effective_rank_z", "val_effective_rank_h"}
    assert wanted <= set(results[0]), f"missing {wanted - set(results[0])}"
    assert all(math.isfinite(results[0][k]) for k in wanted)
    assert results[0] == results[1], "validation views are fixed, so two validations must give identical numbers"
    assert abs(results[0]["val_dim_std_reference"] - 1 / math.sqrt(128)) < 1e-6
    print("ok  validation logs all 8 metrics, finite, and two validations agree exactly:",
          {k: round(results[0][k], 4) for k in ("val_alignment", "val_uniformity", "val_effective_rank_z")})


def test_logged_metrics_equal_an_independent_recomputation():
    """Rebuild the validation views by hand with the same seeds, embed them, and recompute all 7 diagnostics.

    Proves the logged numbers come from the right tensors: h from the encoder, z from the projector,
    view 1 against view 2, and nothing else.
    """
    images, labels = toy_images(48)
    loader = DataLoader(TensorDataset(images, labels), batch_size=16)
    torch.manual_seed(0)
    model = SimCLR(loss_name="nt_xent", temperature=0.1)
    trainer = quiet_trainer()
    trainer.validate(model, dataloaders=loader, verbose=False)
    logged = {k: v.item() for k, v in trainer.callback_metrics.items()}

    hs, z1s, z2s = [], [], []
    with torch.no_grad():
        for batch_index, (batch_images, _) in enumerate(loader):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(VALIDATION_VIEW_SEED + batch_index)
                view1, view2 = model.two_views(batch_images)
            h1 = model.encoder(view1)
            hs.append(h1)
            z1s.append(model.projector(h1))
            z2s.append(model.projector(model.encoder(view2)))
    expected = collapse_report(torch.cat(z1s), torch.cat(z2s), torch.cat(hs))
    for name, value in expected.items():
        assert abs(logged[f"val_{name}"] - value) < 1e-4, f"{name}: logged {logged[f'val_{name}']}, recomputed {value}"
    print("ok  all 7 logged diagnostics equal an independent recomputation from the model's own embeddings")


def test_validation_does_not_disturb_the_training_random_state():
    """validation_step seeds its own views, and must put the global random state back afterwards.

    Called directly, not through a DataLoader: a DataLoader draws one number from the global
    generator whenever it starts iterating, which would hide what this test is about.
    """
    images, labels = toy_images(16)
    model = SimCLR()
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    model.validation_step((images, labels), 0)
    assert torch.equal(torch.rand(3), expected), "validation consumed or reset the global random state"
    print("ok  validation_step leaves the global random state untouched")


def test_a_full_fit_runs_with_bf16_autocast():
    """CPU stand-in for the 16-bit GPU run: the loss and metrics must stay finite under autocast."""
    images, labels = toy_images(64)
    train = DataLoader(TensorDataset(images, labels), batch_size=16, shuffle=True, drop_last=True)
    val = DataLoader(TensorDataset(*toy_images(32, seed=1)), batch_size=16)
    torch.manual_seed(0)
    model = SimCLR(loss_name="nt_logistic", temperature=0.1, semi_hard=True)
    trainer = quiet_trainer(max_epochs=2, precision="bf16-mixed")
    trainer.fit(model, train, val)
    metrics = {k: v.item() for k, v in trainer.callback_metrics.items()}
    assert all(math.isfinite(v) for v in metrics.values()), metrics
    assert "train_loss" in metrics and "val_effective_rank_h" in metrics
    print("ok  a 2-epoch fit under bf16 autocast keeps every logged metric finite")


def test_the_evaluated_representation_is_h_not_z():
    images, _ = toy_images(8)
    model = SimCLR(latent_dim=64, projector_dim=128)
    assert model(images).shape == (8, 64), "forward must return the 64-d encoder output h"
    assert model.embed(images)[1].shape == (8, 128), "the projection z is 128-d"
    print("ok  forward returns h (64-d) and the projection z is 128-d")


if __name__ == "__main__":
    for test in (test_training_step_gives_a_finite_loss_and_trains_encoder_and_projector,
                 test_labels_are_ignored_and_views_are_random, test_loss_goes_down_when_training,
                 test_training_step_wires_views_and_loss_parameters_correctly,
                 test_validation_logs_the_collapse_metrics_and_is_deterministic,
                 test_logged_metrics_equal_an_independent_recomputation,
                 test_validation_does_not_disturb_the_training_random_state,
                 test_a_full_fit_runs_with_bf16_autocast, test_the_evaluated_representation_is_h_not_z):
        print(f"\n== {test.__name__}")
        test()
    print("\nALL SIMCLR TESTS PASSED")
