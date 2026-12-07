"""Aggregate Part B result JSONs into the small CSV tables in summaries/.

    uv run python -m scripts.summarize                                   # results/ -> summaries/
    uv run python -m scripts.summarize --results final_results --selection final_results/selection

Every number in the report comes from these CSVs, and every CSV comes from result JSONs written by train.py.
Accuracies are in percent. Means and stds are over seeds (std is the sample std, 0 with a single seed).
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics

LOSSES = ("nt_xent", "nt_logistic", "triplet")
AUGMENTATION_ORDER = ["crop", "flip", "color_jitter", "grayscale", "blur", "cutout"]
COLLAPSE = ("alignment", "uniformity", "dim_std_mean", "dim_std_min", "dim_std_reference", "effective_rank_z", "effective_rank_h")


def load_runs(results_dir):
    """{run_name: {config, metrics, ...}} for every result JSON in the folder."""
    runs = {}
    for path in glob.glob(os.path.join(results_dir, "*.json")):
        with open(path) as file:
            runs[os.path.basename(path)[:-5]] = json.load(file)
    return runs


def write_csv(out_dir, name, header, rows):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"wrote {name}: {len(rows)} rows")


def percent(value, digits=2):
    return round(100 * value, digits)


def mean_std(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def percent_mean_std(values):
    mean, std = mean_std(values)
    return percent(mean), percent(std)


def collapse_columns(metrics):
    return [round(metrics.get(f"val_{name}", float("nan")), 4) for name in COLLAPSE]


def seed_of(name):
    match = re.search(r"_s(\d+)$", name)
    return int(match[1]) if match else 42


def loss_setting(name):
    """'loss_triplet_m0.5_semi' or 'loss_seedcheck_triplet_m0.5_semi_s43' -> ('triplet', 0.5, True)."""
    match = re.fullmatch(r"loss_(?:seedcheck_)?(nt_xent|nt_logistic|triplet)_([tm])([0-9.]+?)(?:_(semi|all))?(?:_s\d+)?", name)
    if not match:
        return None
    return match[1], float(match[3]), match[4] == "semi"


def budget_tables(selection, out_dir):
    budget = selection.get("budget")
    if not budget:
        return
    rows = []
    for setting in ("proxy", "full"):
        for epoch, top1 in budget[f"{setting}_curve"]:
            rows.append([setting, epoch, percent(top1)])
    write_csv(out_dir, "budget_curves.csv", ["setting", "epoch", "val_knn_top1"], rows)
    write_csv(out_dir, "budget.csv", ["setting", "epochs", "converged"],
              [[s, budget[f"{s}_epochs"], budget[f"{s}_converged"]] for s in ("proxy", "full")])


def loss_tables(runs, out_dir):
    """Search (seed 42), the multi-seed repeat, collapse diagnostics, all validation, proxy setting."""
    search, groups = [], {}
    for name, run in sorted(runs.items()):
        setting = loss_setting(name)
        if setting is None:
            continue
        loss, value, semi = setting
        metrics = run["metrics"]
        groups.setdefault(setting, []).append((seed_of(name), metrics["val_knn_top1"]))
        if seed_of(name) == 42 and "seedcheck" not in name:
            search.append([loss, value, semi, percent(metrics["val_knn_top1"]), metrics.get("best_knn_epoch"),
                           round(metrics["val_loss"], 4), *collapse_columns(metrics)])
    write_csv(out_dir, "loss_search.csv", ["loss", "tau_or_margin", "semi_hard", "val_knn_h", "best_knn_epoch", "val_loss", *COLLAPSE], search)
    rows = []
    for (loss, value, semi), entries in sorted(groups.items()):
        if len(entries) > 1:
            mean, std = percent_mean_std([top1 for _, top1 in entries])
            rows.append([loss, value, semi, len(entries), mean, std])
    write_csv(out_dir, "loss_seedcheck.csv", ["loss", "tau_or_margin", "semi_hard", "seeds", "val_knn_mean", "val_knn_std"], rows)


def loss_eval_tables(runs, selection, out_dir):
    """Frozen k-NN and probe on both datasets and layers, plus collapse metrics of the tuned training runs."""
    groups = {}
    for name, run in runs.items():
        match = re.fullmatch(r"loss_eval_(nt_xent|nt_logistic|triplet|random)_(bottleneck|conv)(_cifar)?_s(\d+)", name)
        if match:
            key = (match[1], match[2], "cifar100" if match[3] else "tiny_imagenet")
            groups.setdefault(key, []).append(run["metrics"])
    rows = []
    for (loss, layer, dataset), metrics in sorted(groups.items()):
        knn, knn_std = percent_mean_std([m["knn_top1"] for m in metrics])
        probe, probe_std = percent_mean_std([m["probe_top1_mean"] for m in metrics])
        rows.append([loss, layer, dataset, len(metrics), knn, knn_std, probe, probe_std])
    write_csv(out_dir, "loss_eval.csv", ["loss", "layer", "dataset", "seeds", "knn_mean", "knn_std", "probe_mean", "probe_std"], rows)

    collapse_rows = []
    for loss, entry in selection.get("loss", {}).get("per_loss", {}).items():
        for seed in (42, 43, 44):
            base = entry["chosen"]
            name = base if seed == 42 else f"loss_seedcheck_{base[len('loss_'):]}_s{seed}"
            if name in runs:
                collapse_rows.append([loss, base, seed, *collapse_columns(runs[name]["metrics"])])
    write_csv(out_dir, "collapse_diagnostics.csv", ["loss", "setting", "seed", *COLLAPSE], collapse_rows)


def batchsize_table(runs, selection, out_dir):
    """The chosen setting at batch 256 vs 64, same epochs, mean over seeds."""
    rows = []
    for loss, entry in selection.get("loss", {}).get("per_loss", {}).items():
        base = entry["chosen"]
        big = [runs[n]["metrics"]["val_knn_top1"] for n in (base, *(f"loss_seedcheck_{base[5:]}_s{s}" for s in (43, 44))) if n in runs]
        small = [runs[f"batchsize_{loss}_b64_s{s}"]["metrics"]["val_knn_top1"] for s in (42, 43, 44) if f"batchsize_{loss}_b64_s{s}" in runs]
        if big and small:
            (b_mean, b_std), (s_mean, s_std) = percent_mean_std(big), percent_mean_std(small)
            rows.append([loss, len(big), b_mean, b_std, len(small), s_mean, s_std, round(s_mean - b_mean, 2)])
    write_csv(out_dir, "batchsize.csv", ["loss", "seeds_256", "knn_256_mean", "knn_256_std", "seeds_64", "knn_64_mean", "knn_64_std", "change_64_minus_256"], rows)


def recipe_of(name):
    match = re.fullmatch(r"aug_([a-z_+]+?)(?:_s(\d+))?", name)
    return (tuple(match[1].split("+")), int(match[2] or 42)) if match else None


def augmentation_tables(runs, selection, out_dir):
    """Singles, pairs (the heatmap matrix), greedy triples and the multi-seed repeat, validation, proxy setting."""
    pool = ["crop", "color_jitter", "grayscale", "blur", "cutout"]
    by_recipe = {}
    for name, run in runs.items():
        parsed = recipe_of(name)
        if parsed:
            by_recipe.setdefault(parsed[0], {})[parsed[1]] = run["metrics"]["val_knn_top1"]
    rows = []
    for recipe, seeds in sorted(by_recipe.items(), key=lambda item: (len(item[0]), item[0])):
        mean, std = percent_mean_std(list(seeds.values()))
        rows.append(["+".join(recipe), len(recipe), len(seeds), percent(seeds[42]) if 42 in seeds else "", mean, std])
    write_csv(out_dir, "aug_recipes.csv", ["recipe", "size", "seeds", "val_knn_seed42", "val_knn_mean", "val_knn_std"], rows)
    matrix = []
    for a in pool:
        row = [a]
        for b in pool:
            key = (a,) if a == b else tuple(x for x in pool if x in (a, b))
            value = by_recipe.get(key, {}).get(42)
            row.append("" if value is None else percent(value))
        matrix.append(row)
    write_csv(out_dir, "aug_heatmap.csv", ["first", *pool], matrix)


def final_tables(runs, selection, out_dir):
    """Best recipe vs SimCLR default, full setting, validation and test, both datasets."""
    rows = []
    for split, pattern in (("val", r"final_eval_(best|default)_(bottleneck|conv)(_cifar)?_s(\d+)"),
                           ("test", r"test_(?:final_)?(best|default|random)(_cifar)?_s(\d+)")):
        groups = {}
        for name, run in runs.items():
            match = re.fullmatch(pattern, name)
            if not match:
                continue
            layer = match[2] if split == "val" else selection.get("layer", {}).get("chosen", "")
            cifar = match[3] if split == "val" else match[2]
            groups.setdefault((match[1], layer, "cifar100" if cifar else "tiny_imagenet"), []).append(run["metrics"])
        for (variant, layer, dataset), metrics in sorted(groups.items()):
            knn, knn_std = percent_mean_std([m["knn_top1"] for m in metrics])
            probe, probe_std = percent_mean_std([m["probe_top1_mean"] for m in metrics])
            rows.append([split, variant, layer, dataset, len(metrics), knn, knn_std, probe, probe_std])
    write_csv(out_dir, "final_comparison.csv", ["split", "variant", "layer", "dataset", "seeds", "knn_mean", "knn_std", "probe_mean", "probe_std"], rows)

    collapse = []
    for variant in ("best", "default"):
        for seed in (42, 43, 44):
            name = f"final_{variant}_s{seed}"
            if name in runs:
                collapse.append([variant, seed, percent(runs[name]["metrics"]["val_knn_top1"]), *collapse_columns(runs[name]["metrics"])])
    write_csv(out_dir, "final_collapse.csv", ["variant", "seed", "val_knn_h", *COLLAPSE], collapse)

    # Proxy validity: does the proxy rank of the recipes match their rank in the full setting (seed 42)?
    proxy_rows = []
    aug = selection.get("aug", {})
    for rank, recipe in enumerate([aug.get("chosen"), *aug.get("runner_ups", [])], start=1):
        if recipe is None:
            continue
        full_name = "final_best_s42" if rank == 1 else f"final_recipe{rank}_s42"
        proxy_name = "aug_" + "+".join(sorted(recipe, key=AUGMENTATION_ORDER.index))
        if full_name in runs and proxy_name in runs:
            proxy_rows.append([rank, "+".join(recipe), percent(runs[proxy_name]["metrics"]["val_knn_top1"]),
                               percent(runs[full_name]["metrics"]["val_knn_top1"])])
    write_csv(out_dir, "proxy_validity.csv", ["proxy_rank", "recipe", "proxy_val_knn", "full_val_knn"], proxy_rows)


def load_selection(selection_dir):
    selection = {}
    for key in ("budget", "loss", "aug", "layer"):
        path = os.path.join(selection_dir, f"{key}.json")
        if os.path.exists(path):
            with open(path) as file:
                selection[key] = json.load(file)
    return selection


def main():
    parser = argparse.ArgumentParser(description="Summarize Part B results into CSV tables.")
    parser.add_argument("--results", default="results")
    parser.add_argument("--selection", default="configs/partB/selection")
    parser.add_argument("--out", default="summaries")
    args = parser.parse_args()
    runs, selection = load_runs(args.results), load_selection(args.selection)
    print(f"{len(runs)} result files, selections: {sorted(selection)}")
    budget_tables(selection, args.out)
    loss_tables(runs, args.out)
    loss_eval_tables(runs, selection, args.out)
    batchsize_table(runs, selection, args.out)
    augmentation_tables(runs, selection, args.out)
    final_tables(runs, selection, args.out)


if __name__ == "__main__":
    main()
