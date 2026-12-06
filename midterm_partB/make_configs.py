"""Write the config files of the Part B experiments, in stages that follow the results.

    python make_configs.py --stage budget          # two pilot runs that show how long SimCLR needs
    python make_configs.py --stage loss_search     # reads the pilots, sets the epoch budget, writes the loss grid
    python make_configs.py --stage loss_seedcheck  # repeats the best 2 settings of each loss with 2 more seeds
    python make_configs.py --stage loss_eval       # picks each loss's setting, writes the frozen evaluations
    python make_configs.py --stage batchsize       # the chosen losses again at batch size 64
    python make_configs.py --stage aug_search      # 5 single augmentations and 10 pairs (the default recipe is reused)
    python make_configs.py --stage aug_greedy      # the best pair plus each remaining augmentation
    python make_configs.py --stage aug_seedcheck   # repeats the best 3 recipes with 2 more seeds, picks one
    python make_configs.py --stage final           # full-setting runs of the best loss, and their evaluations
    python make_configs.py --stage test            # the final test-split evaluations (run once, at the end)

Each experiment is one YAML file (the handout asks for a config per run). Only the keys that differ from
config.DEFAULTS are written. Nothing about the epoch budget, the loss settings or the augmentation recipe is
typed in by hand: every choice is a function of validation results and is saved in configs/partB/selection/.
run_plan.py calls the stages at the right moments.
"""
import argparse
import json
import os
import statistics

import yaml

from augmentations import AUGMENTATION_ORDER, AUGMENTATION_POOL, SIMCLR_DEFAULT

SEEDS = (42, 43, 44)
EXTRA_SEEDS = SEEDS[1:]
LOSSES = ("nt_xent", "nt_logistic", "triplet")
# tau and m are the only tuned values, as the handout says. 0.07 and 0.2 are the lec4 defaults.
TAUS = (0.05, 0.07, 0.1, 0.2, 0.5)
MARGINS = (0.1, 0.2, 0.5, 1.0)
TOP_SETTINGS_PER_LOSS = 2  # settings per loss that get the multi-seed repeat
TOP_RECIPES = 3  # augmentation recipes that get the multi-seed repeat
POOL = AUGMENTATION_POOL
DEFAULT_RECIPE = list(SIMCLR_DEFAULT)

# Pilot runs: the validation k-NN curve of the default recipe with NT-Xent, measured every few epochs.
# The epoch budget of the whole study is read off these curves by plateau_epoch(). The pilot length is also
# the compute cap: if the curve is still rising at its end, the budget is that length and the study is
# reported as budget-limited, not converged.
PILOT_EPOCHS = {"proxy": 60, "full": 100}
KNN_EVERY = 5
PLATEAU_WINDOW = 10  # a plateau needs this many epochs after it without a gain
PLATEAU_GAIN = 0.005  # a gain below 0.5 k-NN points counts as no gain (seed noise is about 0.2 to 0.3)
MIN_BUDGET_EPOCHS = 20  # SimCLR sits on a flat, near-chance plateau at the start, which must not count as converged

PROXY_BASE = {"train_fraction": 0.25, "feature_layer": "conv"}
FULL_BASE = {"train_fraction": 1.0, "feature_layer": "conv"}
DATASETS = ("tiny_imagenet", "cifar100")
LAYERS = ("bottleneck", "conv")

# PLAN_SMOKE=1 shrinks every stage to a few seconds, to test the whole chain on a laptop before spending GPU
# hours. It changes sizes only, never the logic. Not used for real runs.
SMOKE = os.environ.get("PLAN_SMOKE") == "1"
SMOKE_EVAL = {"train_fraction": 0.02, "probe_epochs": 3} if SMOKE else {}
if SMOKE:
    SEEDS, EXTRA_SEEDS = (42, 43), (43,)
    TAUS, MARGINS = (0.1, 0.5), (0.2, 0.5)
    POOL = AUGMENTATION_POOL[:3]
    PILOT_EPOCHS = {"proxy": 6, "full": 6}
    KNN_EVERY, PLATEAU_WINDOW, MIN_BUDGET_EPOCHS = 1, 2, 2
    PROXY_BASE = {**PROXY_BASE, "train_fraction": 0.02}
    FULL_BASE = {**FULL_BASE, "train_fraction": 0.02}

SELECTION_DIR = "configs/partB/selection"
BUDGET_PATH = f"{SELECTION_DIR}/budget.json"
LOSS_PATH = f"{SELECTION_DIR}/loss.json"
AUG_PATH = f"{SELECTION_DIR}/aug.json"
LAYER_PATH = f"{SELECTION_DIR}/layer.json"
AUG_SEARCH_DIR = "configs/partB/aug_search"
AUG_GREEDY_DIR = "configs/partB/aug_greedy"
AUG_SEEDCHECK_DIR = "configs/partB/aug_seedcheck"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def write_config(folder, run_name, settings):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, f"{run_name}.yaml"), "w") as file:
        yaml.safe_dump({"run_name": run_name, **settings}, file, sort_keys=False)


def read_config(folder, run_name):
    """The settings of a config that was written earlier, without its run_name."""
    with open(os.path.join(folder, f"{run_name}.yaml")) as file:
        settings = yaml.safe_load(file)
    settings.pop("run_name")
    return settings


def read_result(run_name):
    with open(f"results/{run_name}.json") as file:
        return json.load(file)


def require_results(run_names, what):
    """Stop with a clear message if a previous stage has not finished, instead of choosing from half the data."""
    missing = [name for name in run_names if not os.path.exists(f"results/{name}.json")]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(run_names)} {what} results are missing from results/ "
                         f"(first: {missing[0]}). Run that step first.")


def save_json(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as file:
        json.dump(content, file, indent=2)


def load_json(path):
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing. Run the earlier stage that writes it.")
    with open(path) as file:
        return json.load(file)


def mean_std(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def knn(run_name):
    """Final-epoch validation k-NN top-1 on h. SimCLR runs have a fixed epoch count, so no best epoch is picked."""
    return read_result(run_name)["metrics"]["val_knn_top1"]


def suffix(seed):
    return "" if seed == 42 else f"_s{seed}"


def encoder_path(run_name):
    return f"outputs/encoders/{run_name}.pt"


# ---------------------------------------------------------------------------
# Stage budget: pilots and the plateau rule
# ---------------------------------------------------------------------------
def plateau_epoch(curve, window=None, gain=None, min_epoch=None):
    """The epoch after which more training stops helping, read from a validation k-NN curve.

    Returns (epoch, converged). The epoch is the smallest measured one, at least min_epoch, such that no
    measurement in the next `window` epochs beats its k-NN by `gain` or more. If no epoch can be confirmed
    that way (the curve is still rising at its end, or is too short to show a full window), the budget is the
    last measured epoch and converged is False: the study is then budget-limited.
    """
    window = PLATEAU_WINDOW if window is None else window
    gain = PLATEAU_GAIN if gain is None else gain
    min_epoch = MIN_BUDGET_EPOCHS if min_epoch is None else min_epoch
    entries = sorted(curve, key=lambda entry: entry["epoch"])
    last_epoch = entries[-1]["epoch"]
    for entry in entries:
        if entry["epoch"] < min_epoch:
            continue
        if entry["epoch"] + window > last_epoch:
            break  # a plateau cannot be confirmed without a full window after it
        later = [e["top1_h"] for e in entries if entry["epoch"] < e["epoch"] <= entry["epoch"] + window]
        if all(value < entry["top1_h"] + gain for value in later):
            return entry["epoch"], True
    return last_epoch, False


def make_budget_pilots(folder="configs/partB/budget"):
    for setting, base in (("proxy", PROXY_BASE), ("full", FULL_BASE)):
        write_config(folder, f"pilot_{setting}", {**base, "max_epochs": PILOT_EPOCHS[setting],
                                                  "knn_every_n_epochs": KNN_EVERY, "save_encoder": False})


def choose_budget():
    """Read both pilot curves, apply the plateau rule, save the evidence and the two epoch counts."""
    require_results(["pilot_proxy", "pilot_full"], "pilot")
    budget = {}
    for setting in ("proxy", "full"):
        curve = read_result(f"pilot_{setting}")["knn_curve"]
        epoch, converged = plateau_epoch(curve)
        budget[f"{setting}_epochs"] = epoch
        budget[f"{setting}_converged"] = converged
        budget[f"{setting}_curve"] = [[e["epoch"], e["top1_h"]] for e in curve]
    save_json(BUDGET_PATH, budget)
    return budget


# ---------------------------------------------------------------------------
# Stage loss_search: the grid over tau and m, with semi-hard negatives on and off
# ---------------------------------------------------------------------------
def loss_run_name(loss, value, semi_hard):
    if loss == "nt_xent":
        return f"loss_nt_xent_t{value}"
    parameter = "t" if loss == "nt_logistic" else "m"
    return f"loss_{loss}_{parameter}{value}_{'semi' if semi_hard else 'all'}"


def loss_grid():
    """(run name, loss, parameter settings) for every point of the search."""
    for tau in TAUS:
        yield loss_run_name("nt_xent", tau, False), "nt_xent", {"temperature": tau}
    for semi_hard in (False, True):
        for tau in TAUS:
            yield loss_run_name("nt_logistic", tau, semi_hard), "nt_logistic", {"temperature": tau, "semi_hard": semi_hard}
        for margin in MARGINS:
            yield loss_run_name("triplet", margin, semi_hard), "triplet", {"margin": margin, "semi_hard": semi_hard}


def make_loss_search(budget, folder="configs/partB/loss_search"):
    """One run per grid point: the proxy setting, seed 42, the SimCLR default recipe. Encoders are saved
    (they are 4 MB each), so the chosen settings can be evaluated later without being trained again."""
    for name, loss, parameters in loss_grid():
        write_config(folder, name, {**PROXY_BASE, "max_epochs": budget["proxy_epochs"], "knn_every_n_epochs": KNN_EVERY,
                                    "loss": loss, **parameters, "seed": 42})


def seed_run(base_name, seed):
    """The run that trained base_name with a given seed: the search run itself for seed 42."""
    if seed == 42:
        return base_name
    return f"loss_seedcheck_{base_name[len('loss_'):]}_s{seed}"


def top_settings(loss, count=None):
    """The `count` search runs of one loss with the highest validation k-NN, best first."""
    count = TOP_SETTINGS_PER_LOSS if count is None else count
    names = [name for name, family, _ in loss_grid() if family == loss]
    require_results(names, "loss search")
    return sorted(names, key=lambda name: (-knn(name), name))[:count]


def make_loss_seedcheck(folder="configs/partB/loss_seedcheck"):
    """Rerun the best settings of every loss with new seeds. One seed on 10k validation images is noisy,
    so a setting is chosen by its mean over 3 seeds, not by one lucky run."""
    for loss in LOSSES:
        for base in top_settings(loss):
            settings = read_config("configs/partB/loss_search", base)
            for seed in EXTRA_SEEDS:
                write_config(folder, seed_run(base, seed), {**settings, "seed": seed})


# ---------------------------------------------------------------------------
# Stage loss_eval: pick the setting of each loss, then evaluate its encoders
# ---------------------------------------------------------------------------
def choose_loss_settings():
    """Per loss, the setting with the best 3-seed mean validation k-NN. Also names the best loss overall."""
    selection = {"per_loss": {}}
    for loss in LOSSES:
        candidates = {}
        for base in top_settings(loss):
            runs = [seed_run(base, seed) for seed in SEEDS]
            require_results(runs, f"{loss} seed-check")
            scores = [knn(run) for run in runs]
            candidates[base] = {"knn_seeds_42_43_44": scores, "mean": mean_std(scores)[0], "std": mean_std(scores)[1]}
        chosen = max(candidates, key=lambda base: candidates[base]["mean"])
        selection["per_loss"][loss] = {"chosen": chosen, "settings": read_config("configs/partB/loss_search", chosen),
                                       "mean": candidates[chosen]["mean"], "candidates": candidates}
    selection["best_loss"] = max(LOSSES, key=lambda loss: selection["per_loss"][loss]["mean"])
    save_json(LOSS_PATH, selection)
    return selection


def evaluation_settings(encoder, dataset, layer, seed, split="val"):
    """A frozen evaluation (mode: evaluate). The random-init encoder (encoder None) depends on the seed too."""
    settings = {**SMOKE_EVAL, "mode": "evaluate", "seed": seed, "dataset": dataset, "feature_layer": layer,
                "probe_seeds": list(SEEDS), "eval_split": split}
    if encoder is not None:
        settings["encoder_path"] = encoder_path(encoder)
    return settings


def dataset_tag(dataset):
    return "_cifar" if dataset == "cifar100" else ""


def make_loss_eval(selection, folder="configs/partB/loss_eval"):
    """k-NN and linear probe of every tuned loss, 3 seeds, both datasets, both layers, plus the random baseline."""
    for loss in LOSSES:
        base = selection["per_loss"][loss]["chosen"]
        for seed in SEEDS:
            for dataset in DATASETS:
                for layer in LAYERS:
                    write_config(folder, f"loss_eval_{loss}_{layer}{dataset_tag(dataset)}_s{seed}",
                                 evaluation_settings(seed_run(base, seed), dataset, layer, seed))
    for seed in SEEDS:
        for dataset in DATASETS:
            for layer in LAYERS:
                write_config(folder, f"loss_eval_random_{layer}{dataset_tag(dataset)}_s{seed}",
                             evaluation_settings(None, dataset, layer, seed))


def make_batchsize(selection, folder="configs/partB/batchsize"):
    """The chosen settings at a second batch size, same epochs, so the loss that depends most on the number
    of negatives shows up. The batch-size-256 reference is the chosen run itself. With a quarter of the batch
    size there are four times as many steps per epoch, which is stated as a caveat in the report."""
    for loss in LOSSES:
        settings = selection["per_loss"][loss]["settings"]
        for seed in SEEDS:
            write_config(folder, f"batchsize_{loss}_b64_s{seed}",
                         {**settings, "batch_size": 64, "seed": seed, "save_encoder": False})


# ---------------------------------------------------------------------------
# Stages aug_search, aug_greedy, aug_seedcheck: the augmentation ablation with NT-Xent
# ---------------------------------------------------------------------------
def recipe_run_name(names):
    return "aug_" + "+".join(name for name in AUGMENTATION_ORDER if name in names)


def pairs_of(pool):
    return [[a, b] for index, a in enumerate(pool) for b in pool[index + 1:]]


def make_aug_search(folder=AUG_SEARCH_DIR):
    """Singles and all pairs, trained with NT-Xent at its tuned temperature. The SimCLR default recipe needs no
    run of its own: the chosen NT-Xent runs of the loss study already used it, with all 3 seeds."""
    nt_xent = load_json(LOSS_PATH)["per_loss"]["nt_xent"]["settings"]
    for recipe in [[name] for name in POOL] + pairs_of(POOL):
        write_config(folder, recipe_run_name(recipe), {**nt_xent, "augmentations": recipe, "save_encoder": False})


def best_pair():
    names = [recipe_run_name(pair) for pair in pairs_of(POOL)]
    require_results(names, "augmentation pair")
    best = max(names, key=lambda name: (knn(name), name))
    return [pair for pair in pairs_of(POOL) if recipe_run_name(pair) == best][0]


def make_aug_greedy(folder=AUG_GREEDY_DIR):
    """SimCLR-style greedy step: the best pair plus each augmentation it does not contain."""
    nt_xent = load_json(LOSS_PATH)["per_loss"]["nt_xent"]["settings"]
    pair = best_pair()
    for extra in [name for name in POOL if name not in pair]:
        write_config(folder, recipe_run_name(pair + [extra]),
                     {**nt_xent, "augmentations": pair + [extra], "save_encoder": False})


def candidate_recipes():
    """Every ablated recipe that has a result: singles, pairs and the greedy triples. The default is a baseline."""
    recipes = [[name] for name in POOL] + pairs_of(POOL)
    pair = best_pair()
    recipes += [pair + [extra] for extra in POOL if extra not in pair]
    require_results([recipe_run_name(recipe) for recipe in recipes], "augmentation")
    return recipes


def ranked_recipes():
    """The ablated recipes, best validation k-NN first (seed 42)."""
    return sorted(candidate_recipes(), key=lambda recipe: (-knn(recipe_run_name(recipe)), recipe_run_name(recipe)))


def recipe_config(recipe):
    """The settings a recipe was first run with: triples come from the greedy stage, the rest from the search."""
    folder = AUG_GREEDY_DIR if len(recipe) == 3 else AUG_SEARCH_DIR
    return read_config(folder, recipe_run_name(recipe))


def make_aug_seedcheck(folder=AUG_SEEDCHECK_DIR):
    for recipe in ranked_recipes()[:TOP_RECIPES]:
        for seed in EXTRA_SEEDS:
            write_config(folder, f"{recipe_run_name(recipe)}_s{seed}", {**recipe_config(recipe), "seed": seed})


def choose_recipe():
    """The recipe with the best 3-seed mean among the top 3. Also keeps the other two for the proxy-validity check,
    and the 3-seed k-NN of the SimCLR default recipe, taken from the chosen NT-Xent runs of the loss study."""
    scored = {}
    for recipe in ranked_recipes()[:TOP_RECIPES]:
        name = recipe_run_name(recipe)
        runs = [name] + [f"{name}_s{seed}" for seed in EXTRA_SEEDS]
        require_results(runs, "augmentation seed-check")
        scores = [knn(run) for run in runs]
        scored[name] = {"recipe": recipe, "knn_seeds_42_43_44": scores, "mean": mean_std(scores)[0], "std": mean_std(scores)[1]}
    ordered = sorted(scored, key=lambda name: -scored[name]["mean"])
    nt_xent_base = load_json(LOSS_PATH)["per_loss"]["nt_xent"]["chosen"]
    default_scores = [knn(seed_run(nt_xent_base, seed)) for seed in SEEDS]
    selection = {"chosen": scored[ordered[0]]["recipe"], "runner_ups": [scored[name]["recipe"] for name in ordered[1:]],
                 "candidates": scored, "default_knn_seeds_42_43_44": default_scores, "default_mean": mean_std(default_scores)[0]}
    save_json(AUG_PATH, selection)
    return selection


# ---------------------------------------------------------------------------
# Stage final: the best loss in the full setting, with the best recipe and with the SimCLR default
# ---------------------------------------------------------------------------
def make_final(folder_train="configs/partB/final_train", folder_eval="configs/partB/final_eval"):
    budget, loss_selection, aug_selection = load_json(BUDGET_PATH), load_json(LOSS_PATH), load_json(AUG_PATH)
    best = loss_selection["per_loss"][loss_selection["best_loss"]]["settings"]
    full = {**best, **FULL_BASE, "max_epochs": budget["full_epochs"], "save_encoder": True}
    for seed in SEEDS:
        write_config(folder_train, f"final_best_s{seed}", {**full, "augmentations": aug_selection["chosen"], "seed": seed})
        write_config(folder_train, f"final_default_s{seed}", {**full, "augmentations": DEFAULT_RECIPE, "seed": seed})
    # The next-best recipes, once each: do the recipes rank the same in the full setting as in the proxy?
    for rank, recipe in enumerate(aug_selection["runner_ups"], start=2):
        write_config(folder_train, f"final_recipe{rank}_s42", {**full, "augmentations": recipe, "seed": 42})
    for variant in ("best", "default"):
        for seed in SEEDS:
            for dataset in DATASETS:
                for layer in LAYERS:
                    write_config(folder_eval, f"final_eval_{variant}_{layer}{dataset_tag(dataset)}_s{seed}",
                                 evaluation_settings(f"final_{variant}_s{seed}", dataset, layer, seed))


# ---------------------------------------------------------------------------
# Stage test: the final models on the test split, once
# ---------------------------------------------------------------------------
def choose_h_layer():
    """The layer used as h for the test numbers: the one with the higher mean validation k-NN on Tiny-ImageNet
    over the final models. Chosen on validation only, before any test run."""
    scores = {layer: [] for layer in LAYERS}
    for variant in ("best", "default"):
        for seed in SEEDS:
            for layer in LAYERS:
                name = f"final_eval_{variant}_{layer}_s{seed}"
                require_results([name], "final evaluation")
                scores[layer].append(read_result(name)["metrics"]["knn_top1"])
    means = {layer: statistics.mean(values) for layer, values in scores.items()}
    chosen = max(means, key=means.get)
    save_json(LAYER_PATH, {"chosen": chosen, "mean_val_knn": means})
    return chosen


def make_test(folder="configs/partB/test"):
    layer = choose_h_layer()
    for variant in ("best", "default"):
        for seed in SEEDS:
            for dataset in DATASETS:
                write_config(folder, f"test_final_{variant}{dataset_tag(dataset)}_s{seed}",
                             evaluation_settings(f"final_{variant}_s{seed}", dataset, layer, seed, split="test"))
    for seed in SEEDS:
        for dataset in DATASETS:
            write_config(folder, f"test_random{dataset_tag(dataset)}_s{seed}",
                         evaluation_settings(None, dataset, layer, seed, split="test"))
    return layer


STAGES = ["budget", "loss_search", "loss_seedcheck", "loss_eval", "batchsize", "aug_search", "aug_greedy",
          "aug_seedcheck", "final", "test"]


def run_stage(stage):
    if stage == "budget":
        make_budget_pilots()
    elif stage == "loss_search":
        budget = choose_budget()
        print(f"Epoch budget: proxy {budget['proxy_epochs']} (converged: {budget['proxy_converged']}), "
              f"full {budget['full_epochs']} (converged: {budget['full_converged']})")
        make_loss_search(budget)
    elif stage == "loss_seedcheck":
        make_loss_seedcheck()
    elif stage == "loss_eval":
        selection = choose_loss_settings()
        print("Chosen settings:", {loss: selection["per_loss"][loss]["chosen"] for loss in LOSSES},
              "best loss:", selection["best_loss"])
        make_loss_eval(selection)
    elif stage == "batchsize":
        make_batchsize(load_json(LOSS_PATH))
    elif stage == "aug_search":
        make_aug_search()
    elif stage == "aug_greedy":
        make_aug_greedy()
    elif stage == "aug_seedcheck":
        make_aug_seedcheck()
    elif stage == "final":
        selection = choose_recipe()
        print(f"Chosen recipe: {selection['chosen']}, runner-ups: {selection['runner_ups']}")
        make_final()
    elif stage == "test":
        print(f"h layer for the test numbers: {make_test()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the Part B experiment configs, stage by stage.")
    parser.add_argument("--stage", required=True, choices=STAGES)
    stage = parser.parse_args().stage
    run_stage(stage)
    print(f"Stage {stage} done.")
