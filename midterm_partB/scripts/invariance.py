"""What does the encoder ignore? Feature invariance to each augmentation: summaries/invariance.csv.

    uv run python -m scripts.invariance [--data-dir ../midterm/dataset/]

For 2000 validation images and each augmentation of the pool (forced to fire), compare the representation h of the
clean image with h of the augmented image. The score is
    (cos(h_clean, h_aug) - cos(h_clean, h_other)) / (1 - cos(h_clean, h_other))
where h_other is a different, unrelated image. 1 means the augmentation does not move the representation at all,
0 means it moves it as far as swapping in another image. The score is averaged over the 3 final seeds of each variant.
The random-init encoder (same 3 seeds) is the reference: it shows how invariant the architecture is before training.
Run it with the encoders in outputs/encoders/ (copied from Drive).
"""
import argparse
import csv
import os

import torch

from augmentations import AUGMENTATION_POOL, build_gpu_augmentation
from datamodule import TinyImageNetDataModule
from model import build_encoder, build_feature_extractor

SEEDS = (42, 43, 44)
IMAGE_COUNT = 2000


def invariance_score(extractor, images, augment, generator_seed):
    """Mean normalized similarity between clean and augmented features, see the module docstring."""
    with torch.no_grad():
        torch.manual_seed(generator_seed)
        clean = torch.nn.functional.normalize(extractor(images), dim=1)
        augmented = torch.nn.functional.normalize(extractor(augment(images)), dim=1)
        other = clean.roll(1, dims=0)  # a different image, as a baseline for "unrelated"
        same = (clean * augmented).sum(1).mean()
        unrelated = (clean * other).sum(1).mean()
    return ((same - unrelated) / (1 - unrelated)).item()


def load_encoder(variant, seed):
    encoder = build_encoder(64)
    if variant == "random":
        torch.manual_seed(seed)
        encoder = build_encoder(64)
    else:
        encoder.load_state_dict(torch.load(f"outputs/encoders/final_{variant}_s{seed}.pt", map_location="cpu"))
    return encoder.eval()


def main():
    parser = argparse.ArgumentParser(description="Feature invariance to each augmentation.")
    parser.add_argument("--data-dir", default="dataset/")
    parser.add_argument("--out", default="summaries")
    args = parser.parse_args()

    datamodule = TinyImageNetDataModule(data_dir=args.data_dir)
    datamodule.setup()
    images = datamodule.val_ds.tensors[0][:IMAGE_COUNT].float() / 255.0

    rows = []
    for variant in ("best", "default", "random"):
        for layer in ("bottleneck", "conv"):
            for name in AUGMENTATION_POOL:
                augment = build_gpu_augmentation([name], always_apply=True)
                scores = [invariance_score(build_feature_extractor(load_encoder(variant, seed), layer), images, augment, seed)
                          for seed in SEEDS]
                rows.append([variant, layer, name, round(sum(scores) / len(scores), 4), round(torch.tensor(scores).std().item(), 4)])
                print(rows[-1])
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "invariance.csv"), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["variant", "layer", "augmentation", "invariance_mean", "invariance_std"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
