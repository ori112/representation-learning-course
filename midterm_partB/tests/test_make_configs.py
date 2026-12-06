"""Checks for make_configs.py: the whole chain of stages on simulated results with known answers.
Run from midterm_partB/:  uv run python tests/test_make_configs.py

Each stage writes configs. The test then "trains" them by writing a fake result for every config, with scores
built so the correct choice is known in advance, and checks that the next stage makes exactly that choice.
The fake data contains traps that a careless selection rule would fall into:
  - a loss setting that is lucky on seed 42 only, so choosing by one seed gives the wrong answer
  - an augmentation recipe that wins on seed 42 but loses on the 3-seed mean
  - a flat, near-chance stretch at the start of the pilot curve, which must not count as converged
"""
import glob
import json
import math
import os
import sys
import tempfile

import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import make_configs as mc  # noqa: E402
from config import load_config  # noqa: E402

assert not mc.SMOKE, "run these tests without PLAN_SMOKE"


def write_result(name, metrics, curve=None):
    os.makedirs("results", exist_ok=True)
    with open(f"results/{name}.json", "w") as file:
        json.dump({"config": {}, "metrics": metrics, "knn_curve": curve}, file)


def simulate(folder, score):
    """Pretend every config in a folder was trained: write results/<run>.json with the metrics score(settings) gives."""
    paths = sorted(glob.glob(f"{folder}/*.yaml"))
    assert paths, f"no configs in {folder}"
    for path in paths:
        settings = load_config(path)
        write_result(settings["run_name"], score(settings))
    return len(paths)


def curve(values_by_epoch):
    return [{"epoch": epoch, "top1_h": value, "top1_bottleneck": value, "top1_conv": value}
            for epoch, value in values_by_epoch.items()]


def ok(message):
    print("ok ", message)


# ---------------------------------------------------------------------------
# The plateau rule on its own
# ---------------------------------------------------------------------------
def test_plateau_rule():
    rising = {e: 0.01 * (e // 5) for e in range(5, 105, 5)}
    assert mc.plateau_epoch(curve(rising)) == (100, False)
    ok("a curve still rising at its end gives its last epoch and converged = False (budget-limited)")

    flat_after_30 = {e: 0.01 * min(e // 5, 6) for e in range(5, 105, 5)}
    assert mc.plateau_epoch(curve(flat_after_30)) == (30, True)
    ok("a curve that rises until epoch 30 and then stays flat gives epoch 30, converged")

    flat_start = {e: (0.03 if e <= 15 else 0.03 + 0.01 * (e // 5 - 3)) for e in range(5, 65, 5)}
    epoch, converged = mc.plateau_epoch(curve(flat_start))
    assert (epoch, converged) == (60, False), (epoch, converged)
    ok("a flat near-chance stretch at the start does not count as a plateau")

    small_noise = {e: 0.06 + (0.002 if (e // 5) % 2 else -0.002) for e in range(20, 85, 5)}  # swings of 0.4 points
    assert mc.plateau_epoch(curve(small_noise)) == (20, True)
    ok("noise that swings less than the 0.5 point gain threshold counts as a plateau from the first epoch")

    big_noise = {e: 0.06 + (0.003 if (e // 5) % 2 else -0.003) for e in range(20, 85, 5)}  # swings of 0.6 points
    assert mc.plateau_epoch(curve(big_noise)) == (25, True)
    ok("noise that swings 0.6 points makes epoch 20 look improvable, so the first local high (epoch 25) is the plateau")

    assert mc.plateau_epoch(curve({5: 0.01, 10: 0.02, 15: 0.03, 20: 0.04, 25: 0.04})) == (25, False)
    ok("a curve too short to show a full window after the plateau is not trusted")

    climbing = {e: 0.05 + 0.006 * min((e - 20) // 5, 4) for e in range(20, 70, 5)}  # +0.6 points per step until 40
    assert mc.plateau_epoch(curve(climbing)) == (40, True)
    ok("gains of 0.6 points inside the window are real, so the plateau is the epoch where they stop (40)")

    late_step = {e: (0.05 if e <= 40 else 0.056) for e in range(20, 70, 5)}  # the step comes 20 epochs after epoch 20
    assert mc.plateau_epoch(curve(late_step)) == (20, True)
    ok("by design a gain that arrives more than 10 epochs later is not seen: the rule means no gain in the next 10 epochs")


# ---------------------------------------------------------------------------
# The whole chain
# ---------------------------------------------------------------------------
def loss_score(settings):
    """Peaked in tau or m. NT-Xent is best, then NT-Logistic, then the triplet. Semi-hard helps a little."""
    loss = settings["loss"]
    base = {"nt_xent": 0.060, "nt_logistic": 0.050, "triplet": 0.040}[loss]
    peak = {"nt_xent": 0.1, "nt_logistic": 0.2, "triplet": 0.5}[loss]
    value = settings["margin"] if loss == "triplet" else settings["temperature"]
    score = base + 0.02 - 0.02 * abs(math.log10(value / peak))
    if loss != "nt_xent" and settings.get("semi_hard"):
        score += 0.004
    if loss == "nt_xent" and settings["temperature"] == 0.05:  # the trap: lucky on seed 42 only
        score += 0.04 if settings["seed"] == 42 else -0.02
    return {"val_knn_top1": score, "val_knn_top1_conv": score, "val_knn_top1_bottleneck": score - 0.01}


def aug_score(settings):
    """crop and color jitter help. A third augmentation costs a little. The trap: crop + color jitter is lucky on seed 42."""
    names = settings["augmentations"]
    score = 0.060 + 0.020 * ("crop" in names) + 0.015 * ("color_jitter" in names) + 0.002 * ("grayscale" in names)
    score -= 0.003 * max(0, len(names) - 2)
    if sorted(names) == ["color_jitter", "crop"] and settings["seed"] != 42:
        score -= 0.010
    return {"val_knn_top1": score}


def eval_score(settings, conv_bonus=0.02):
    return {"knn_top1": 0.10 + (conv_bonus if settings["feature_layer"] == "conv" else 0.0)}


def check_all_configs_load(folder):
    for path in sorted(glob.glob(f"{folder}/**/*.yaml", recursive=True)):
        config = load_config(path)
        assert config["run_name"] == os.path.basename(path)[:-5], path
        assert config["mode"] in ("pretrain_simclr", "evaluate", "finetune"), path


def run_chain(conv_better=True):
    # --- budget
    mc.make_budget_pilots()
    pilots = {n: load_config(f"configs/partB/budget/{n}.yaml") for n in ("pilot_proxy", "pilot_full")}
    assert pilots["pilot_proxy"]["train_fraction"] == 0.25 and pilots["pilot_proxy"]["max_epochs"] == 60
    assert pilots["pilot_full"]["train_fraction"] == 1.0 and pilots["pilot_full"]["max_epochs"] == 100
    assert pilots["pilot_proxy"]["loss"] == "nt_xent" and pilots["pilot_proxy"]["save_encoder"] is False
    try:
        mc.choose_budget()
    except SystemExit:
        ok("choosing the budget before the pilots finished stops with a clear message")
    else:
        raise AssertionError("must stop when pilot results are missing")
    write_result("pilot_proxy", {"val_knn_top1": 0.07}, curve({e: 0.01 * min(e // 5, 6) for e in range(5, 65, 5)}))
    write_result("pilot_full", {"val_knn_top1": 0.09}, curve({e: 0.005 * (e // 5) for e in range(5, 105, 5)}))
    budget = mc.choose_budget()
    assert (budget["proxy_epochs"], budget["proxy_converged"]) == (30, True), budget
    assert (budget["full_epochs"], budget["full_converged"]) == (100, False), budget
    ok("budget: proxy 30 epochs (converged), full 100 epochs (still rising, flagged budget-limited)")

    # --- loss search
    mc.make_loss_search(budget)
    configs = sorted(glob.glob("configs/partB/loss_search/*.yaml"))
    assert len(configs) == 23, len(configs)
    assert len({os.path.basename(c) for c in configs}) == 23
    xent = load_config("configs/partB/loss_search/loss_nt_xent_t0.07.yaml")
    assert xent["max_epochs"] == 30 and xent["train_fraction"] == 0.25 and xent["seed"] == 42 and xent["semi_hard"] is False
    assert load_config("configs/partB/loss_search/loss_triplet_m0.5_semi.yaml")["semi_hard"] is True
    assert load_config("configs/partB/loss_search/loss_nt_logistic_t0.2_all.yaml")["loss"] == "nt_logistic"
    ok("loss search: 23 distinct configs, proxy setting, epochs taken from the budget")
    try:
        mc.make_loss_seedcheck()
    except SystemExit:
        ok("seed check before the search finished stops with a clear message")
    else:
        raise AssertionError("must stop when search results are missing")
    simulate("configs/partB/loss_search", loss_score)

    # --- loss seed check
    mc.make_loss_seedcheck()
    seedcheck = sorted(glob.glob("configs/partB/loss_seedcheck/*.yaml"))
    assert len(seedcheck) == 12, len(seedcheck)
    assert {load_config(p)["seed"] for p in seedcheck} == {43, 44}
    names = {os.path.basename(p)[:-5] for p in seedcheck}
    assert "loss_seedcheck_nt_xent_t0.05_s43" in names and "loss_seedcheck_nt_xent_t0.1_s44" in names
    assert not any("t0.5_s" in n and "nt_xent" in n for n in names), "only the top 2 settings of each loss are repeated"
    ok("loss seed check: 12 configs (top 2 settings x 3 losses x 2 seeds), including the lucky tau 0.05")
    try:
        mc.choose_loss_settings()
    except SystemExit:
        ok("choosing loss settings before the seed check finished stops with a clear message")
    else:
        raise AssertionError("must stop when seed-check results are missing")
    simulate("configs/partB/loss_seedcheck", loss_score)

    # --- loss selection: the trap
    selection = mc.choose_loss_settings()
    chosen = {loss: selection["per_loss"][loss]["chosen"] for loss in mc.LOSSES}
    assert chosen["nt_xent"] == "loss_nt_xent_t0.1", chosen
    assert chosen["nt_logistic"] == "loss_nt_logistic_t0.2_semi", chosen
    assert chosen["triplet"] == "loss_triplet_m0.5_semi", chosen
    assert selection["best_loss"] == "nt_xent"
    lucky = selection["per_loss"]["nt_xent"]["candidates"]["loss_nt_xent_t0.05"]
    assert lucky["knn_seeds_42_43_44"][0] > selection["per_loss"]["nt_xent"]["candidates"]["loss_nt_xent_t0.1"]["knn_seeds_42_43_44"][0]
    ok(f"loss selection avoids the seed-42 trap and picks {chosen}, best loss nt_xent")
    assert json.load(open(mc.LOSS_PATH))["best_loss"] == "nt_xent"

    # --- loss evaluation configs
    mc.make_loss_eval(selection)
    evals = sorted(glob.glob("configs/partB/loss_eval/*.yaml"))
    assert len(evals) == 48, len(evals)
    seed43 = load_config("configs/partB/loss_eval/loss_eval_triplet_conv_cifar_s43.yaml")
    assert seed43["encoder_path"] == "outputs/encoders/loss_seedcheck_triplet_m0.5_semi_s43.pt"
    assert seed43["dataset"] == "cifar100" and seed43["feature_layer"] == "conv" and seed43["eval_split"] == "val"
    seed42 = load_config("configs/partB/loss_eval/loss_eval_nt_xent_bottleneck_s42.yaml")
    assert seed42["encoder_path"] == "outputs/encoders/loss_nt_xent_t0.1.pt" and seed42["dataset"] == "tiny_imagenet"
    assert load_config("configs/partB/loss_eval/loss_eval_random_conv_s44.yaml")["encoder_path"] is None
    ok("loss evaluation: 48 configs, seed 43 and 44 encoders come from the seed-check runs, random baseline has no encoder")

    # --- batch size
    mc.make_batchsize(selection)
    batch = sorted(glob.glob("configs/partB/batchsize/*.yaml"))
    assert len(batch) == 9
    b = load_config("configs/partB/batchsize/batchsize_nt_xent_b64_s43.yaml")
    assert b["batch_size"] == 64 and b["temperature"] == 0.1 and b["max_epochs"] == 30 and b["seed"] == 43 and b["save_encoder"] is False
    ok("batch size: 9 configs, the tuned setting at batch 64 with the same epochs")

    # --- augmentation ablation
    mc.make_aug_search()
    aug = sorted(glob.glob("configs/partB/aug_search/*.yaml"))
    assert len(aug) == 15, len(aug)
    assert not os.path.exists("configs/partB/aug_search/aug_default.yaml")
    a = load_config("configs/partB/aug_search/aug_crop+color_jitter.yaml")
    assert a["augmentations"] == ["crop", "color_jitter"] and a["loss"] == "nt_xent" and a["temperature"] == 0.1
    ok("augmentation search: 5 singles and 10 pairs with NT-Xent at its tuned tau, no duplicate default run")
    simulate("configs/partB/aug_search", aug_score)

    assert mc.best_pair() == ["crop", "color_jitter"]
    mc.make_aug_greedy()
    triples = sorted(os.path.basename(p)[:-5] for p in glob.glob("configs/partB/aug_greedy/*.yaml"))
    assert triples == ["aug_crop+color_jitter+blur", "aug_crop+color_jitter+cutout", "aug_crop+color_jitter+grayscale"], triples
    ok("greedy step: the best pair crop + color jitter plus each of the 3 remaining augmentations")
    simulate("configs/partB/aug_greedy", aug_score)

    mc.make_aug_seedcheck()
    seedcheck_aug = sorted(os.path.basename(p)[:-5] for p in glob.glob("configs/partB/aug_seedcheck/*.yaml"))
    assert len(seedcheck_aug) == 6, seedcheck_aug
    assert "aug_crop+color_jitter_s43" in seedcheck_aug and "aug_crop+color_jitter+grayscale_s44" in seedcheck_aug
    assert load_config("configs/partB/aug_seedcheck/aug_crop+color_jitter+grayscale_s43.yaml")["augmentations"] == [
        "crop", "color_jitter", "grayscale"]
    ok("augmentation seed check: top 3 recipes (a pair and two triples) x 2 seeds, triples read from the greedy folder")
    simulate("configs/partB/aug_seedcheck", aug_score)

    recipe = mc.choose_recipe()
    assert recipe["chosen"] == ["crop", "color_jitter", "grayscale"], recipe["chosen"]
    assert ["crop", "color_jitter"] in recipe["runner_ups"] and len(recipe["runner_ups"]) == 2
    assert abs(recipe["default_mean"] - 0.08) < 1e-9, "the default recipe baseline is the chosen NT-Xent runs"
    ok("recipe selection avoids the seed-42 trap: crop + color jitter + grayscale wins on the 3-seed mean")

    # --- final
    mc.make_final()
    train = sorted(os.path.basename(p)[:-5] for p in glob.glob("configs/partB/final_train/*.yaml"))
    assert len(train) == 8 and "final_recipe2_s42" in train and "final_recipe3_s42" in train, train
    best = load_config("configs/partB/final_train/final_best_s43.yaml")
    assert best["train_fraction"] == 1.0 and best["max_epochs"] == 100 and best["seed"] == 43 and best["loss"] == "nt_xent"
    assert best["temperature"] == 0.1 and best["augmentations"] == ["crop", "color_jitter", "grayscale"]
    default = load_config("configs/partB/final_train/final_default_s44.yaml")
    assert default["augmentations"] == ["crop", "flip", "color_jitter", "grayscale", "blur"] and default["max_epochs"] == 100
    final_evals = sorted(glob.glob("configs/partB/final_eval/*.yaml"))
    assert len(final_evals) == 24
    fe = load_config("configs/partB/final_eval/final_eval_default_conv_cifar_s43.yaml")
    assert fe["encoder_path"] == "outputs/encoders/final_default_s43.pt" and fe["dataset"] == "cifar100"
    ok("final: 8 full-setting runs (best and default recipe x 3 seeds, plus 2 runner-ups) and 24 evaluations")

    # --- test split, layer chosen on validation
    try:
        mc.make_test()
    except SystemExit:
        ok("the test stage refuses to run before the final evaluations exist")
    else:
        raise AssertionError("test stage must wait for the validation evaluations")
    simulate("configs/partB/final_eval", lambda s: eval_score(s, 0.02 if conv_better else -0.02))
    layer = mc.make_test()
    assert layer == ("conv" if conv_better else "bottleneck"), layer
    tests = sorted(glob.glob("configs/partB/test/*.yaml"))
    assert len(tests) == 18, len(tests)
    assert {load_config(p)["eval_split"] for p in tests} == {"test"} and {load_config(p)["feature_layer"] for p in tests} == {layer}
    assert load_config("configs/partB/test/test_random_cifar_s42.yaml")["encoder_path"] is None
    ok(f"test stage: 18 configs on the test split with h = {layer}, chosen on validation only")

    check_all_configs_load("configs/partB")
    ok("every generated config loads with config.load_config and its run_name equals its file name")
    return chosen, recipe


def in_temporary_folder(function, *args):
    """Run a test inside an empty temporary folder, and always step back out so Windows can delete it."""
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        try:
            return function(*args)
        finally:
            os.chdir(HERE)


def test_full_chain_conv_wins_the_layer_choice():
    in_temporary_folder(run_chain, True)


def test_layer_choice_can_go_the_other_way():
    in_temporary_folder(run_chain, False)


if __name__ == "__main__":
    for test in (test_plateau_rule, test_full_chain_conv_wins_the_layer_choice, test_layer_choice_can_go_the_other_way):
        print(f"\n== {test.__name__}")
        test()
    print("\nALL MAKE_CONFIGS TESTS PASSED")
