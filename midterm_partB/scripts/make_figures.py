"""Draw the Part B figures from the CSV tables in summaries/ (written by scripts.summarize).

    uv run python -m scripts.make_figures                 # summaries/ -> figures/

A figure whose CSV is missing or empty is skipped, so this can be run after any stage.
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LOSS_COLORS = {"nt_xent": "tab:blue", "nt_logistic": "tab:orange", "triplet": "tab:green"}


def read_rows(summaries, name):
    path = os.path.join(summaries, name)
    if not os.path.exists(path):
        return []
    with open(path) as file:
        return list(csv.DictReader(file))


def save(figure, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    figure.tight_layout()
    figure.savefig(os.path.join(out_dir, name), dpi=160)
    plt.close(figure)
    print(f"wrote {name}")


def budget_figure(summaries, out_dir):
    """The pilot k-NN curves the epoch budget is computed from."""
    rows = read_rows(summaries, "budget_curves.csv")
    if not rows:
        return
    figure, axis = plt.subplots(figsize=(5, 3.5))
    for setting in ("proxy", "full"):
        points = [(int(r["epoch"]), float(r["val_knn_top1"])) for r in rows if r["setting"] == setting]
        axis.plot(*zip(*points), marker="o", label=f"{setting} data")
    for r in read_rows(summaries, "budget.csv"):
        axis.axvline(int(r["epochs"]), linestyle="--", linewidth=0.8, color="gray")
    axis.set_xlabel("epoch")
    axis.set_ylabel("validation k-NN top-1 (%)")
    axis.set_title("Pilot curves (dashed: chosen budgets)")
    axis.legend()
    save(figure, out_dir, "b_budget_curves.png")


def tau_sweep_figure(summaries, out_dir):
    """Validation k-NN against tau (NT-Xent, NT-Logistic) or margin (triplet), semi-hard on and off."""
    rows = read_rows(summaries, "loss_search.csv")
    if not rows:
        return
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for axis, loss in zip(axes, LOSS_COLORS):
        for semi_hard, style in (("False", "-o"), ("True", "--s")):
            points = sorted((float(r["tau_or_margin"]), float(r["val_knn_h"])) for r in rows
                            if r["loss"] == loss and r["semi_hard"] == semi_hard)
            if points:
                axis.plot(*zip(*points), style, color=LOSS_COLORS[loss], label="semi-hard" if semi_hard == "True" else "all negatives")
        axis.set_xscale("log")
        values = sorted({float(r["tau_or_margin"]) for r in rows if r["loss"] == loss})
        axis.set_xticks(values, [f"{v:g}" for v in values])
        axis.minorticks_off()
        axis.set_xlabel("margin m" if loss == "triplet" else "temperature tau")
        axis.set_title(loss)
        axis.legend()
    axes[0].set_ylabel("validation k-NN top-1 (%)")
    save(figure, out_dir, "b_tau_sweep.png")


def collapse_figure(summaries, out_dir):
    """Per-dimension std of z-hat (with the 1/sqrt(d) reference), alignment and uniformity of the tuned losses."""
    rows = read_rows(summaries, "collapse_diagnostics.csv")
    if not rows:
        return
    losses = [loss for loss in LOSS_COLORS if any(r["loss"] == loss for r in rows)]
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for axis, (column, title) in zip(axes, (("dim_std_mean", "mean per-dimension std of z-hat"),
                                            ("alignment", "alignment (lower is better)"),
                                            ("uniformity", "uniformity (lower is better)"))):
        for position, loss in enumerate(losses):
            values = [float(r[column]) for r in rows if r["loss"] == loss]
            axis.scatter([position] * len(values), values, color=LOSS_COLORS[loss])
        axis.set_xticks(range(len(losses)), losses)
        axis.set_title(title, fontsize=9)
    reference = float(rows[0]["dim_std_reference"])
    axes[0].axhline(reference, linestyle="--", color="gray", label="1/sqrt(d), uniform sphere")
    axes[0].legend(fontsize=7)
    save(figure, out_dir, "b_collapse.png")


def batchsize_figure(summaries, out_dir):
    rows = read_rows(summaries, "batchsize.csv")
    if not rows:
        return
    figure, axis = plt.subplots(figsize=(5, 3.4))
    width = 0.38
    for offset, (label, prefix) in zip((-width / 2, width / 2), (("batch 256", "256"), ("batch 64", "64"))):
        axis.bar([i + offset for i in range(len(rows))], [float(r[f"knn_{prefix}_mean"]) for r in rows], width,
                 yerr=[float(r[f"knn_{prefix}_std"]) for r in rows], capsize=3, label=label)
    axis.set_xticks(range(len(rows)), [r["loss"] for r in rows])
    axis.set_ylabel("validation k-NN top-1 (%)")
    axis.set_title("Batch size sensitivity (mean and std over seeds)")
    axis.legend()
    save(figure, out_dir, "b_batchsize.png")


def heatmap_figure(summaries, out_dir):
    """SimCLR Fig. 5 style: the diagonal is a single augmentation, off-diagonal cells are pairs."""
    rows = read_rows(summaries, "aug_heatmap.csv")
    if not rows:
        return
    names = list(rows[0])[1:]
    values = [[float(r[name]) if r[name] != "" else float("nan") for name in names] for r in rows]
    figure, axis = plt.subplots(figsize=(5.2, 4.4))
    image = axis.imshow(values, cmap="viridis")
    axis.set_xticks(range(len(names)), names, rotation=45, ha="right")
    axis.set_yticks(range(len(names)), names)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            if value == value:
                light = value < (min(v for r in values for v in r if v == v) + max(v for r in values for v in r if v == v)) / 2
                axis.text(j, i, f"{value:.1f}", ha="center", va="center", color="white" if light else "black", fontsize=8)
    figure.colorbar(image, label="validation k-NN top-1 (%)")
    axis.set_title("Augmentation singles (diagonal) and pairs")
    save(figure, out_dir, "b_aug_heatmap.png")


def final_figure(summaries, out_dir):
    rows = [r for r in read_rows(summaries, "final_comparison.csv") if r["split"] == "val"]
    if not rows:
        return
    figure, axis = plt.subplots(figsize=(6, 3.5))
    groups = sorted({(r["dataset"], r["layer"]) for r in rows})
    width = 0.38
    for offset, variant in zip((-width / 2, width / 2), ("best", "default")):
        means = [next((float(r["probe_mean"]) for r in rows if r["variant"] == variant and (r["dataset"], r["layer"]) == g), 0) for g in groups]
        stds = [next((float(r["probe_std"]) for r in rows if r["variant"] == variant and (r["dataset"], r["layer"]) == g), 0) for g in groups]
        axis.bar([i + offset for i in range(len(groups))], means, width, yerr=stds, capsize=3, label=f"{variant} recipe")
    axis.set_xticks(range(len(groups)), [f"{d}\n{layer}" for d, layer in groups], fontsize=8)
    axis.set_ylabel("linear probe top-1 (%)")
    axis.set_title("Best recipe vs SimCLR default (validation, full setting)")
    axis.legend()
    save(figure, out_dir, "b_final_comparison.png")


def main():
    parser = argparse.ArgumentParser(description="Draw the Part B figures.")
    parser.add_argument("--summaries", default="summaries")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()
    for draw in (budget_figure, tau_sweep_figure, collapse_figure, batchsize_figure, heatmap_figure, final_figure):
        draw(args.summaries, args.out)


if __name__ == "__main__":
    main()
