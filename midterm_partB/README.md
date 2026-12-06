# Part B: contrastive losses and augmentations in SimCLR

Representation Learning 2026, midterm part B. A small SimCLR (the lec4 encoder and projection head) is trained
on Tiny-ImageNet with three contrastive losses (NT-Xent, NT-Logistic, margin triplet), then with different
augmentation recipes. Part A lives in `../midterm/` and is not changed.

The layout follows `lec4/`: a flat folder run with `python train.py`, LightningModules in `model.py`, a
LightningDataModule in `datamodule.py`. One difference: every run reads a YAML config (`--config`), as the assignment requires.

## Three ways to check this work

| | what you do | needs | time |
|---|---|---|---|
| 1. Unit tests and wiring | run the test files and one tiny config | a laptop, no GPU | a few minutes |
| 2. Whole plan in miniature | `PLAN_SMOKE=1 python run_plan.py`, every stage shrunk | a laptop, no GPU | under an hour |
| 3. Full run | open the Colab notebook and run its cells | a Google account, free T4 GPU | many hours, restartable |

### Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repo root:

```bash
git clone -b midterm https://github.com/ori112/representation-learning-course.git
cd representation-learning-course
uv sync
cd midterm_partB
```

### 1. Tests and wiring

```bash
uv run python tests/test_losses.py   # and the other files in tests/
uv run python train.py --config configs/smoke.yaml
```

Tiny-ImageNet downloads itself on first use (Hugging Face
`zh-plus/tiny-imagenet`, about 160 MB) into `dataset/` (not committed). CIFAR-100 does the same when an evaluation asks for it.
Each run prints `Final metrics`, writes `results/<run_name>.json` and logs to `outputs/tb_logs/<run_name>/`.

### 2. The whole plan in miniature

```bash
PLAN_SMOKE=1 uv run python run_plan.py
PLAN_SMOKE=1 uv run python run_plan.py --only test
```

### 3. Full run on Colab

<https://colab.research.google.com/github/ori112/representation-learning-course/blob/midterm/midterm_partB/notebooks/colab_launcher.ipynb>

Use a T4 runtime. Run the first two code cells (they mount your Drive, clone the repo, install
`requirements.txt`, and keep outputs in a `rl_midterm_b/` Drive folder), then the plan cell `!python run_plan.py`.
After a disconnect run the same cells again: finished runs are skipped and an interrupted run resumes from its checkpoint.
The last cell, `!python run_plan.py --only test`, produces the test-split numbers once, at the end.

## What the plan does (`run_plan.py`)

`make_configs.py` and `run_plan.py` only write YAML configs and call `train.py` once per config. Nothing is typed in by hand:
each stage reads the validation results of the previous one and saves its choice in `configs/partB/selection/*.json`.

| step | what it does |
|---|---|
| pilot | NT-Xent on 25% of the data (60 epochs) and on all of it (100 epochs). Validation k-NN is logged every 5 epochs. The epoch budget of the study is the first epoch after which the next 10 epochs add less than 0.5 k-NN points (at least 20), for each setting |
| loss_search | NT-Xent and NT-Logistic over tau in {0.05, 0.07, 0.1, 0.2, 0.5}, triplet over margin in {0.1, 0.2, 0.5, 1.0}, semi-hard negatives on and off for the last two |
| loss_seedcheck | the best 2 settings per loss with seeds 43 and 44. The setting with the best 3-seed mean is chosen |
| loss_eval | k-NN and linear probe of the three tuned losses (3 seeds) and a random encoder, on Tiny-ImageNet and CIFAR-100 |
| batchsize | the tuned losses again at batch size 64 |
| aug_search | NT-Xent with each of 5 single augmentations and all 10 pairs |
| aug_greedy | the best pair plus each remaining augmentation |
| aug_seedcheck | the best 3 recipes with 2 more seeds |
| final_train, final_eval | the best loss with the best recipe and with the SimCLR default recipe, full setting, 3 seeds, evaluated on both datasets |
| test | the same evaluations on the test split. Only with `--only test` |

Fixed across all runs and never tuned: encoder, projector, optimizer (Adam 1e-3), batch size 256, epochs, seeds 42 to 44.
Splits: 90k train images, a 10k hold-out for every decision, the official validation split as the test set.

Two choices to know about. The epoch budget uses a plateau rule, so a very slow steady climb below 0.5 points per
10 epochs counts as converged, and the report says when a run is still rising at its budget. Semi-hard negatives are
those with s_ip - w < s_ik < s_ip, where w is the margin for the triplet loss and a fixed 0.2 for NT-Logistic.

## Files

| file | role |
|---|---|
| `train.py`, `run_plan.py`, `make_configs.py` | entry point, plan runner, stage config writer |
| `config.py`, `utils.py` | default values and YAML loader, `build_model` |
| `model.py` | encoder, projector, `SimCLR`, `EncoderClassifier` |
| `losses.py` | `nt_xent_loss`, `nt_logistic_loss`, `triplet_loss`, semi-hard mask |
| `collapse_metrics.py` | alignment, uniformity, per-dimension std, effective rank |
| `augmentations.py` | lec4 transforms and the GPU (kornia) augmentation pool |
| `datamodule.py`, `evaluation.py`, `callbacks.py` | data, frozen k-NN and probe, k-NN monitor |
| `scripts/visualize_augmentations.py` | augmentation chain figure (`figures/`) |
| `tests/` | unit tests for every module above |
