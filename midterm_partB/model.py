"""Models for Part B: the small encoder and, later, the SimCLR module.

The small encoder is the same one used in Part A, so Part A and Part B results compare directly.
EncoderClassifier is only used for the fine-tuning comparison with the Part A models.
"""
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
import torchvision
from torch import nn, optim

from augmentations import SIMCLR_DEFAULT, build_gpu_augmentation
from collapse_metrics import collapse_report
from losses import contrastive_loss


def build_encoder(latent_dim=64):
    """The course small encoder, adapted from 1x28x28 (MNIST) to 3x64x64 (Tiny-ImageNet).

    Two stride-2 convolutions halve the image twice (64 -> 32 -> 16), and a 3x3 kernel
    with padding 1 does that exactly. Channels grow 3 -> 32 -> 64 as the map shrinks.
    A linear layer then compresses 64*16*16 numbers into a short vector h.

    It is a plain nn.Sequential on purpose: encoder[:4] returns the conv feature map
    [B, 64, 16, 16], so the choice of which layer to use as h can be tested by slicing.
    There is no batch-norm, matching the course encoder.
    """
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),   # [B, 3, 64, 64]  -> [B, 32, 32, 32]
        nn.ReLU(),                                              # same shape
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # [B, 32, 32, 32] -> [B, 64, 16, 16]
        nn.ReLU(),                                              # same shape
        nn.Flatten(),                                           # [B, 64, 16, 16] -> [B, 16384]
        nn.Linear(64 * 16 * 16, latent_dim),                    # [B, 16384]      -> [B, latent_dim]
    )


def build_feature_extractor(encoder, feature_layer):
    """Return the module whose output is the representation h that gets evaluated.

    "bottleneck" is the whole encoder (the 64-d Linear output). "conv" stops after the
    second ReLU and average-pools 16x16 to 4x4, giving 64*4*4 = 1024 numbers. Pooling
    keeps the probe small: the raw map has 16384 numbers per image.
    """
    if feature_layer == "bottleneck":
        return encoder
    if feature_layer == "conv":
        return nn.Sequential(encoder[:4], nn.AdaptiveAvgPool2d(4), nn.Flatten())
    raise ValueError(f"Unknown feature_layer: {feature_layer}")


# ---------------------------------------------------------------------------
# SimCLR: contrastive pre-training on two augmented views of each image.
# Same structure as the lec4 SimCLR class: the small encoder, then a projection head g, then a
# contrastive loss. The loss is selected by name, so the three losses differ in nothing else.
# ---------------------------------------------------------------------------
VALIDATION_VIEW_SEED = 1234  # the validation views are drawn from this seed, so every epoch sees the same two views


def build_projector(latent_dim, projector_dim):
    """g(h): Linear -> ReLU -> Linear with a hidden layer 4 times the output width, as in lec4.

    The loss acts on z = g(h), and the evaluation uses h from before the head: the head absorbs
    the invariances the loss asks for, so h keeps more of the information (lecture 4).
    """
    return nn.Sequential(
        nn.Linear(latent_dim, 4 * projector_dim),
        nn.ReLU(inplace=True),
        nn.Linear(4 * projector_dim, projector_dim),
    )


class SimCLR(pl.LightningModule):
    """Contrastive pre-training of the small encoder.

    The DataModule hands over clean float images in [0, 1] and their labels, which are ignored.
    Both views are made on the GPU inside the module, with new random parameters per image.
    The projector is not part of the evaluated representation. The encoder is what gets saved.
    """

    def __init__(self, latent_dim=64, projector_dim=128, learning_rate=1e-3, loss_name="nt_xent",
                 temperature=0.07, margin=0.2, semi_hard=False, augmentations=SIMCLR_DEFAULT):
        super().__init__()
        self.save_hyperparameters()
        self.encoder = build_encoder(latent_dim)
        self.projector = build_projector(latent_dim, projector_dim)
        self.augment = build_gpu_augmentation(list(augmentations))
        self.validation_batches = []  # (h, z1, z2) of each validation batch, collapsed into metrics at epoch end

    def forward(self, images):
        """The representation h that is evaluated, not the projection."""
        return self.encoder(images)

    def two_views(self, images):
        """Two independent augmentations of the same batch. No gradient, and no 16-bit rounding of the pixels."""
        with torch.no_grad(), torch.autocast(device_type=images.device.type, enabled=False):
            return self.augment(images), self.augment(images)

    def embed(self, views):
        h = self.encoder(views)
        return h, self.projector(h)

    def contrastive(self, z1, z2):
        return contrastive_loss(self.hparams.loss_name, z1, z2, temperature=self.hparams.temperature,
                                margin=self.hparams.margin, semi_hard=self.hparams.semi_hard)

    def training_step(self, batch, batch_idx):
        images, _ = batch  # the label is never used
        view1, view2 = self.two_views(images)
        _, z1 = self.embed(view1)
        _, z2 = self.embed(view2)
        loss = self.contrastive(z1, z2)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        positive_similarity = F.cosine_similarity(z1.detach().float(), z2.detach().float(), dim=1).mean()
        self.log("train_pos_sim", positive_similarity, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        images, _ = batch
        # Fixed random state per batch: every epoch (and every model) sees the same two validation
        # views, so the metrics change only when the model changes. fork_rng puts the training
        # random state back afterwards.
        devices = [images.device] if images.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(VALIDATION_VIEW_SEED + batch_idx)
            view1, view2 = self.two_views(images)
        h1, z1 = self.embed(view1)
        _, z2 = self.embed(view2)
        self.log("val_loss", self.contrastive(z1, z2), on_epoch=True)
        self.validation_batches.append(tuple(t.detach().float().cpu() for t in (h1, z1, z2)))

    def on_validation_epoch_end(self):
        batches, self.validation_batches = self.validation_batches, []
        if self.trainer.sanity_checking or not batches:
            return
        h, z1, z2 = (torch.cat(parts) for parts in zip(*batches))
        self.log_dict({f"val_{name}": value for name, value in collapse_report(z1, z2, h).items()})

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.hparams.learning_rate)


# ---------------------------------------------------------------------------
# Supervised classifier on top of an encoder: fine-tuning and the from-scratch baseline.
# One class covers both: pretrained weights = fine-tuning, random init = supervised baseline.
# The recipe is identical, so any accuracy gap comes from the pretraining alone.
# ---------------------------------------------------------------------------
def top_k_correct(logits, labels, k):
    """Number of samples whose true class is among the k highest logits."""
    top_classes = logits.topk(min(k, logits.shape[1]), dim=1).indices
    return (top_classes == labels[:, None]).any(dim=1).float().sum()


class EncoderClassifier(pl.LightningModule):
    """encoder (trainable) -> linear head over the classes.

    The encoder gets a smaller learning rate than the head: pretrained weights should
    move gently, while the new head starts from scratch and needs larger steps. For the
    from-scratch baseline both rates are set equal in the config.
    """

    def __init__(self, encoder, feature_layer="bottleneck", num_classes=200,
                 learning_rate=1e-3, encoder_learning_rate=1e-4, weight_decay=1e-4):
        super().__init__()
        self.save_hyperparameters(ignore=["encoder"])
        self.features = build_feature_extractor(encoder, feature_layer)
        with torch.no_grad():  # find the feature size by pushing one dummy image through
            feature_dim = self.features(torch.zeros(1, 3, 64, 64)).shape[1]
        self.head = nn.Linear(feature_dim, num_classes)

    def forward(self, images):
        return self.head(self.features(images))

    def training_step(self, batch, batch_idx):
        images, labels = batch
        loss = F.cross_entropy(self(images), labels)
        self.log("train_loss", loss)
        return loss

    def _evaluate_batch(self, batch, prefix):
        """Log top-1/top-5 accuracy of a batch, averaged over the whole epoch."""
        images, labels = batch
        logits = self(images)
        for k in (1, 5):
            self.log(f"{prefix}_top{k}", top_k_correct(logits, labels, k) / len(labels),
                     on_epoch=True, on_step=False, prog_bar=(k == 1), batch_size=len(labels))

    def validation_step(self, batch, batch_idx):
        self._evaluate_batch(batch, "val")

    def test_step(self, batch, batch_idx):
        self._evaluate_batch(batch, "test")

    def configure_optimizers(self):
        return optim.Adam([
            {"params": self.features.parameters(), "lr": self.hparams.encoder_learning_rate},
            {"params": self.head.parameters(), "lr": self.hparams.learning_rate},
        ], weight_decay=self.hparams.weight_decay)
