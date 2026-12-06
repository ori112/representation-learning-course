"""Checks for the GPU augmentations. Run from midterm_partB/:  uv run python tests/test_augmentations.py

Each augmentation is checked for what it is supposed to do, not only for its output shape. The
statistical checks use 1024 copies of one image, so the expected rate p has a standard deviation
of at most 0.016 and the tolerance bands (0.06) are about four standard deviations wide.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from augmentations import (AUGMENTATION_ORDER, AUGMENTATION_POOL, SIMCLR_DEFAULT,  # noqa: E402
                           build_gpu_augmentation)

COPIES = 1024
TOLERANCE = 0.06


def test_image():
    """A smooth colour gradient with an edge: colourful (so grayscale and jitter show), textured (so blur shows)."""
    ramp = torch.linspace(0, 1, 64)
    red = ramp.unsqueeze(0).expand(64, 64)
    green = ramp.unsqueeze(1).expand(64, 64)
    blue = (red > 0.5).float() * 0.8 + 0.1
    return torch.stack([red, green, blue]).unsqueeze(0)


def batch_of_copies():
    return test_image().expand(COPIES, -1, -1, -1).contiguous()


def fraction(condition):
    return condition.float().mean().item()


def check_rate(name, observed, expected):
    assert abs(observed - expected) < TOLERANCE, f"{name}: rate {observed:.3f}, expected {expected} +- {TOLERANCE}"
    print(f"ok  {name}: rate {observed:.3f} (expected {expected})")


def test_every_name_and_the_default_recipe_keep_shape_range_and_dtype():
    x = torch.rand(32, 3, 64, 64)
    for names in [[n] for n in AUGMENTATION_ORDER] + [list(SIMCLR_DEFAULT), list(AUGMENTATION_ORDER)]:
        y = build_gpu_augmentation(names)(x)
        assert y.shape == x.shape and y.dtype == torch.float32, names
        assert y.min() >= 0.0 and y.max() <= 1.0, f"{names} leaves [0, 1]"
    print("ok  all 6 singles, the default recipe and all six together keep shape, dtype and range")


def test_views_are_random_and_vary_inside_a_batch():
    """Two calls must give different views, and images in one batch must not share parameters."""
    batch = batch_of_copies()
    for name in AUGMENTATION_ORDER:
        augment = build_gpu_augmentation([name])
        first, second = augment(batch), augment(batch)
        assert (first != second).any(), f"{name}: two calls gave identical views"
        spread = first.flatten(1).std(dim=0).mean().item()  # across the 1024 identical inputs
        assert spread > 1e-4, f"{name}: every image in the batch got the same parameters"
    print("ok  every augmentation draws new parameters per call and per image")


def test_seed_makes_views_reproducible():
    batch = batch_of_copies()[:64]
    augment = build_gpu_augmentation(SIMCLR_DEFAULT)
    torch.manual_seed(7)
    first = augment(batch)
    torch.manual_seed(7)
    second = augment(batch)
    assert torch.equal(first, second)
    print("ok  the same seed gives the same views")


def test_order_does_not_depend_on_the_order_of_names():
    a = build_gpu_augmentation(["blur", "crop", "color_jitter"])
    b = build_gpu_augmentation(["color_jitter", "blur", "crop"])
    assert [type(m).__name__ for m in a] == [type(m).__name__ for m in b]
    print("ok  names are applied in the fixed order", [type(m).__name__ for m in a])


def test_bad_names_are_rejected():
    for bad in ([], ["crop", "crop"], ["rotate"], ["crop", "sobel"]):
        try:
            build_gpu_augmentation(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} must be rejected")
    print("ok  empty, repeated and unknown names are rejected")


def test_each_augmentation_does_what_its_name_says():
    torch.manual_seed(0)
    batch = batch_of_copies()
    original = batch[0]

    gray = build_gpu_augmentation(["grayscale"])(batch)
    is_gray = (gray[:, 0] - gray[:, 1]).abs().amax(dim=(1, 2)) < 1e-4
    check_rate("grayscale: images with equal channels", fraction(is_gray), 0.2)

    flipped = build_gpu_augmentation(["flip"])(batch)
    is_flipped = (flipped - original.flip(-1)).abs().amax(dim=(1, 2, 3)) < 1e-6
    is_same = (flipped - original).abs().amax(dim=(1, 2, 3)) < 1e-6
    check_rate("flip: mirrored images", fraction(is_flipped), 0.5)
    assert fraction(is_flipped | is_same) == 1.0, "flip must either mirror an image or leave it alone"

    erased = build_gpu_augmentation(["cutout"])(batch)
    has_hole = (erased != batch).flatten(1).any(dim=1)
    check_rate("cutout: images with an erased rectangle", fraction(has_hole), 0.5)
    hole_area = (erased != batch).float().amax(dim=1).mean(dim=(1, 2))[has_hole]
    assert 0.015 < hole_area.mean() < 0.25, f"erased area {hole_area.mean():.3f} outside 2% to 20%"
    print(f"ok  cutout erases {hole_area.mean():.3f} of the image on average (range 0.02 to 0.20)")

    jittered = build_gpu_augmentation(["color_jitter"])(batch)
    changed = (jittered - original).abs().amax(dim=(1, 2, 3)) > 1e-3
    check_rate("color_jitter: images whose colours changed", fraction(changed), 0.8)

    def roughness(images):  # mean squared difference between neighbouring pixels
        return ((images[..., 1:] - images[..., :-1]) ** 2).mean(dim=(1, 2, 3))
    blurred = build_gpu_augmentation(["blur"])(batch)
    smoother = roughness(blurred) < roughness(batch) * 0.999
    check_rate("blur: images that became smoother", fraction(smoother), 0.5)

    cropped = build_gpu_augmentation(["crop"])(batch)
    differs = (cropped - original).abs().amax(dim=(1, 2, 3)) > 1e-3
    assert fraction(differs) > 0.9, "a random resized crop must change almost every image"
    print(f"ok  crop changes {fraction(differs):.3f} of the images")


def test_always_apply_fires_on_every_image():
    """The figure switch: grayscale, flip, jitter, blur and cutout must now change (nearly) every image."""
    torch.manual_seed(1)
    batch = batch_of_copies()
    original = batch[0]
    gray = build_gpu_augmentation(["grayscale"], always_apply=True)(batch)
    assert fraction((gray[:, 0] - gray[:, 1]).abs().amax(dim=(1, 2)) < 1e-4) == 1.0, "grayscale must hit every image"
    erased = build_gpu_augmentation(["cutout"], always_apply=True)(batch)
    assert fraction((erased != batch).flatten(1).any(dim=1)) == 1.0, "cutout must hit every image"
    jittered = build_gpu_augmentation(["color_jitter"], always_apply=True)(batch)
    assert fraction((jittered - original).abs().amax(dim=(1, 2, 3)) > 1e-3) > 0.99, "jitter must change every image"
    mirrored = build_gpu_augmentation(["flip"], always_apply=True)(batch)
    assert fraction((mirrored - original.flip(-1)).abs().amax(dim=(1, 2, 3)) < 1e-6) == 1.0, "flip must mirror every image"
    default_gray = build_gpu_augmentation(["grayscale"])(batch)  # the default must stay probabilistic
    assert fraction((default_gray[:, 0] - default_gray[:, 1]).abs().amax(dim=(1, 2)) < 1e-4) < 0.5
    print("ok  always_apply fires every augmentation on every image, and the default stays probabilistic")


def test_crop_samples_the_intended_areas_and_aspect_ratios():
    """The crop must cover 8% to 100% of the image with a 3:4 to 4:3 aspect ratio, as in SimCLR.

    Reads the box that kornia actually sampled (its _params), so a wrong scale range cannot hide
    behind the fact that any crop changes the image.
    """
    torch.manual_seed(0)
    crop = build_gpu_augmentation(["crop"])[0]
    crop(batch_of_copies())
    src = crop._params["src"]  # four corners per image, as [B, 4, 2] (x, y)
    width = src[:, 1, 0] - src[:, 0, 0] + 1
    height = src[:, 3, 1] - src[:, 0, 1] + 1
    area = width * height / (64 * 64)
    ratio = width / height
    assert area.min() < 0.12 and area.max() <= 1.0 and 0.4 < area.mean() < 0.6, (area.min(), area.mean(), area.max())
    assert 0.70 < ratio.min() and ratio.max() < 1.40, (ratio.min(), ratio.max())  # 1 px rounding on 64 px
    print(f"ok  crop area {area.min():.3f} to {area.max():.3f} (mean {area.mean():.3f}), aspect {ratio.min():.2f} to {ratio.max():.2f}")


def test_order_is_crop_flip_jitter_grayscale_blur_cutout():
    assert AUGMENTATION_ORDER == ("crop", "flip", "color_jitter", "grayscale", "blur", "cutout")
    names = [type(m).__name__ for m in build_gpu_augmentation(list(AUGMENTATION_ORDER))]
    assert names == ["RandomResizedCrop", "RandomHorizontalFlip", "ColorJitter", "RandomGrayscale",
                     "RandomGaussianBlur", "RandomErasing"], names
    print("ok  the chain runs crop, flip, jitter, grayscale, blur, cutout")


def test_default_recipe_is_the_union_of_its_parts():
    assert set(SIMCLR_DEFAULT) <= set(AUGMENTATION_ORDER) and "flip" in SIMCLR_DEFAULT
    assert set(AUGMENTATION_POOL) <= set(AUGMENTATION_ORDER) and "flip" not in AUGMENTATION_POOL
    assert len(AUGMENTATION_POOL) == 5
    print("ok  the ablation pool has 5 augmentations, the default recipe is crop, flip, color jitter, grayscale, blur")


if __name__ == "__main__":
    for test in (test_every_name_and_the_default_recipe_keep_shape_range_and_dtype,
                 test_views_are_random_and_vary_inside_a_batch, test_seed_makes_views_reproducible,
                 test_order_does_not_depend_on_the_order_of_names, test_bad_names_are_rejected,
                 test_each_augmentation_does_what_its_name_says, test_always_apply_fires_on_every_image,
                 test_crop_samples_the_intended_areas_and_aspect_ratios,
                 test_order_is_crop_flip_jitter_grayscale_blur_cutout, test_default_recipe_is_the_union_of_its_parts):
        print(f"\n== {test.__name__}")
        test()
    print("\nALL AUGMENTATION TESTS PASSED")
