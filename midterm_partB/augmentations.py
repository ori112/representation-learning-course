import kornia.augmentation as K
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.transforms import v2


class ContrastiveTransformations:
    """Apply one transform twice and return the two views.

    Each call samples new random parameters, so xi and xj differ.
    The base transform is whatever policy you pass in.
    """

    def __init__(self, base_transforms):
        self.base_transforms = base_transforms

    def __call__(self, x):
        xi = self.base_transforms(x)
        xj = self.base_transforms(x)
        return xi, xj


def build_simclr_transform():
    """One SimCLR view of a 28x28 grayscale image.

    Same steps as the notebook: crop, horizontal flip, color jitter, grayscale,
    and a gaussian blur. Blur kernels have to be odd, and 10% of 28 is 2, so
    the kernel is 3. Normalization matches the other MNIST transforms.
    """
    color_jitter = v2.ColorJitter(0.8, 0.8, 0.8, 0.2)
    return v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.RandomResizedCrop(size=28),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomApply([color_jitter], p=0.8),
            v2.RandomGrayscale(p=0.2),
            v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.5),
            v2.Normalize((0.1307,), (0.3081,)),
        ]
    )


def build_mnist_transforms():
    train_transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            v2.Normalize((0.1307,), (0.3081,)),
        ]
    )
    eval_transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize((0.1307,), (0.3081,)),
        ]
    )
    return train_transform, eval_transform


# ---------------------------------------------------------------------------
# Input corruptions for the robustness and invariance tests (kept from Part A).
# All functions take a float image batch in [0, 1] shaped [B, 3, H, W] and return a
# corrupted copy of the same shape and range.
# ---------------------------------------------------------------------------

PATCH_SIZE = 8  # masking removes 8x8 blocks: 64/8 = 8x8 grid of patches


def gaussian_noise(images, strength):
    """Add N(0, strength^2) noise, then clip back to the valid pixel range."""
    return (images + strength * torch.randn_like(images)).clamp(0.0, 1.0)


def patch_masking(images, strength):
    """Zero out whole 8x8 patches, each one dropped with probability `strength`.

    Patches rather than single pixels: a single missing pixel is easy to fill in
    from its neighbors, but a missing patch forces the encoder to use context.
    """
    batch, _, height, width = images.shape
    patch_grid = torch.rand(batch, 1, height // PATCH_SIZE, width // PATCH_SIZE, device=images.device) < strength
    pixel_mask = F.interpolate(patch_grid.float(), scale_factor=PATCH_SIZE, mode="nearest")
    return images * (1.0 - pixel_mask)


# ---------------------------------------------------------------------------
# GPU augmentations for SimCLR, built from a list of names so the ablation is config-driven.
# kornia draws new random parameters for every image in the batch (torchvision v2 would share
# them across the batch) and runs on the GPU, which avoids the 2-core CPU bottleneck of Colab.
#
# Parameters follow lec4 and the SimCLR paper and are fixed, not tuned: the handout tunes only
# the loss parameters. The one size-dependent value, the blur kernel, is about 10% of the 64 px
# side, as in SimCLR.
# ---------------------------------------------------------------------------

# The order in which augmentations are applied, whatever order the names are listed in.
AUGMENTATION_ORDER = ("crop", "flip", "color_jitter", "grayscale", "blur", "cutout")
# The five augmentations that the ablation singles and pairs choose from. Flip is left out of the
# pool because it is nearly free, and it is part of the SimCLR default recipe below.
AUGMENTATION_POOL = ("crop", "color_jitter", "grayscale", "blur", "cutout")
# The lec4 / SimCLR default recipe, the baseline that the best ablated recipe is compared with.
SIMCLR_DEFAULT = ("crop", "flip", "color_jitter", "grayscale", "blur")


def build_gpu_augmentation(names, image_size=64, always_apply=False):
    """One SimCLR view: an nn.Module mapping a float batch [B, 3, H, W] in [0, 1] to augmented images.

    names is any subset of AUGMENTATION_ORDER. Each call samples fresh parameters per image, so
    calling the module twice on the same batch gives the two views.

    always_apply makes every augmentation fire on every image. Training never uses it. It is only
    for figures, where an augmentation that fires with probability 0.2 would often look like no change.
    """
    names = list(names)
    unknown = set(names) - set(AUGMENTATION_ORDER)
    if unknown or not names or len(set(names)) != len(names):
        raise ValueError(f"names must be a non-empty set without repeats from {AUGMENTATION_ORDER}, got {names}")
    kernel_size = int(image_size * 0.1) // 2 * 2 + 1  # odd, about 10% of the side: 7 for 64 px

    def probability(default):
        return 1.0 if always_apply else default

    available = {
        # a crop covering 8% to 100% of the image area, resized back to full size
        "crop": K.RandomResizedCrop(size=(image_size, image_size), scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3)),
        "flip": K.RandomHorizontalFlip(p=probability(0.5)),
        # strength-1.0 SimCLR jitter, applied to 80% of the images
        "color_jitter": K.ColorJitter(0.8, 0.8, 0.8, 0.2, p=probability(0.8)),
        "grayscale": K.RandomGrayscale(p=probability(0.2)),
        "blur": K.RandomGaussianBlur(kernel_size=(kernel_size, kernel_size), sigma=(0.1, 2.0), p=probability(0.5)),
        # cutout: erase one rectangle of 2% to 20% of the area
        "cutout": K.RandomErasing(scale=(0.02, 0.2), ratio=(0.3, 3.3), p=probability(0.5)),
    }
    return nn.Sequential(*[available[name] for name in AUGMENTATION_ORDER if name in names])

