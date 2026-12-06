"""Run the whole Part B experiment plan from zero, in order, one config per run through train.py.

    python run_plan.py              # everything except the test split. Finished runs are skipped.
    python run_plan.py --only test  # the final test-split evaluations (do this once, after the rest looks right)
    python run_plan.py --dry-run    # list what would run, run nothing

The order is the experiment itself:
  pilot           two NT-Xent runs whose validation k-NN curves set the epoch budget of the whole study
  loss_search     NT-Xent, NT-Logistic and the margin triplet over tau or m, semi-hard negatives on and off
  loss_seedcheck  the best 2 settings of each loss again with 2 more seeds, so a setting is chosen by a 3-seed mean
  loss_eval       k-NN and linear probe of the tuned losses on Tiny-ImageNet and CIFAR-100, plus a random encoder
  batchsize       the tuned losses again at batch size 64
  aug_search      NT-Xent with each single augmentation and each pair (5 + 10 runs)
  aug_greedy      the best pair plus each remaining augmentation
  aug_seedcheck   the best 3 recipes again with 2 more seeds, the best 3-seed mean is chosen
  final_train     the best loss in the full setting, with the best recipe and with the SimCLR default recipe
  final_eval      k-NN and probe of those final models on both datasets
  test            the final evaluations on the test split, once

Nothing about the epoch budget, the loss settings or the recipe is typed in: make_configs.py reads the results
and writes the next configs ("stages"). After a Colab disconnect, run it again: runs whose
results/<run_name>.json exists are skipped and an interrupted run resumes from its last checkpoint. A failing
run stops the plan, so a problem is seen right away and not buried under later runs.
"""
import argparse
import glob
import os
import subprocess
import sys

# (step name, config glob, make_configs stage to run first or None, only when asked for)
PLAN = [
    ("pilot", "configs/partB/budget/*.yaml", "budget", False),
    ("loss_search", "configs/partB/loss_search/*.yaml", "loss_search", False),
    ("loss_seedcheck", "configs/partB/loss_seedcheck/*.yaml", "loss_seedcheck", False),
    ("loss_eval", "configs/partB/loss_eval/*.yaml", "loss_eval", False),
    ("batchsize", "configs/partB/batchsize/*.yaml", "batchsize", False),
    ("aug_search", "configs/partB/aug_search/*.yaml", "aug_search", False),
    ("aug_greedy", "configs/partB/aug_greedy/*.yaml", "aug_greedy", False),
    ("aug_seedcheck", "configs/partB/aug_seedcheck/*.yaml", "aug_seedcheck", False),
    ("final_train", "configs/partB/final_train/*.yaml", "final", False),
    ("final_eval", "configs/partB/final_eval/*.yaml", None, False),
    ("test", "configs/partB/test/*.yaml", "test", True),  # the final numbers: run once, at the end
]


def run(command, dry_run):
    print("+", " ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description="Run the Part B experiment plan.")
    parser.add_argument("--only", choices=[step[0] for step in PLAN], help="run just this step")
    parser.add_argument("--dry-run", action="store_true", help="show what would happen, run nothing")
    args = parser.parse_args()

    for step, config_glob, stage, only_when_asked in PLAN:
        if (args.only and step != args.only) or (only_when_asked and args.only != step):
            continue
        if stage is not None:
            run([sys.executable, "make_configs.py", "--stage", stage], args.dry_run)
        configs = sorted(glob.glob(config_glob))
        todo = [path for path in configs if not os.path.exists(f"results/{os.path.basename(path)[:-5]}.json")]
        print(f"\n=== {step}: {len(todo)} of {len(configs)} runs to do ({config_glob})", flush=True)
        for index, config_path in enumerate(todo, start=1):
            print(f"--- {step} {index}/{len(todo)}: {config_path}", flush=True)
            run([sys.executable, "train.py", "--config", config_path], args.dry_run)
    print("\nDry run only, nothing was run." if args.dry_run else "\nPlan finished.")


if __name__ == "__main__":
    main()
