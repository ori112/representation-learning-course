"""Draw example augmentation chains for the report: figures/b2_augmentation_chains.png.

    uv run python -m scripts.visualize_augmentations [--data-dir ../midterm/dataset/]

Each row is one validation image. The columns are the original, each of the five pool
augmentations alone (forced to fire, so the effect is visible), and then the SimCLR default recipe, so a reader can see what each
augmentation does and what the encoder is asked to ignore. The seed is fixed, so the figure
is reproducible.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from augmentations import AUGMENTATION_POOL, SIMCLR_DEFAULT, build_gpu_augmentation  # noqa: E402
from datamodule import TinyImageNetDataModule  # noqa: E402

ROWS_CLASS_IDS = (3, 40, 90, 150)  # four fixed classes, so the figure does not depend on a lucky pick
NICE_NAMES = {"crop": "random crop", "color_jitter": "color jitter", "grayscale": "grayscale",
              "blur": "gaussian blur", "cutout": "cutout"}


def first_image_of_each_class(val_ds, class_ids):
    images, labels = val_ds.tensors
    return torch.stack([images[(labels == class_id).nonzero()[0, 0]] for class_id in class_ids]).float() / 255.0


def main():
    parser = argparse.ArgumentParser(description="Augmentation example figure")
    parser.add_argument("--data-dir", default="dataset/")
    parser.add_argument("--out", default="figures/b2_augmentation_chains.png")
    args = parser.parse_args()

    datamodule = TinyImageNetDataModule(data_dir=args.data_dir)
    datamodule.setup()
    originals = first_image_of_each_class(datamodule.val_ds, ROWS_CLASS_IDS)

    columns = [("original", None)] + [(NICE_NAMES[name], [name]) for name in AUGMENTATION_POOL]
    columns.append(("SimCLR default\n(" + ", ".join(SIMCLR_DEFAULT) + ")", list(SIMCLR_DEFAULT)))

    torch.manual_seed(0)
    fig, axes = plt.subplots(len(originals), len(columns), figsize=(2.0 * len(columns), 2.1 * len(originals)))
    for column, (title, names) in enumerate(columns):
        # singles are shown applied, so every column visibly does something. The default recipe keeps its real probabilities.
        views = originals if names is None else build_gpu_augmentation(names, always_apply=len(names) == 1)(originals)
        for row in range(len(originals)):
            axes[row][column].imshow(views[row].permute(1, 2, 0).clamp(0, 1).numpy())
            axes[row][column].set_xticks([])
            axes[row][column].set_yticks([])
            if row == 0:
                axes[row][column].set_title(title, fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
