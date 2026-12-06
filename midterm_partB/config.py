"""Run configuration: defaults here, overridden by one YAML file per experiment.

Every run is `python train.py --config configs/<name>.yaml`. The YAML only lists
what differs from DEFAULTS, so each file reads as "what this experiment changes".

Open choices that the handout does not fix are taken from the lec4 SimCLR pipeline where lec4
states a value (Adam at 1e-3, latent size 64, projector width 128, batch size 256, temperature
0.07, margin 0.2) and are never hand-tuned. Only the loss parameters (temperature, margin) are
tuned, as the handout says.
"""
import yaml

DEFAULTS = {
    # --- run identity and paths
    "run_name": "simclr_default",
    "mode": "pretrain_simclr",     # pretrain_simclr | finetune | evaluate (see utils.build_model / train.py)
    "seed": 42,                    # fixed seed: same init and data order on every rerun
    "data_dir": "dataset/",        # cached Tiny-ImageNet tensors live here
    "output_dir": "outputs",       # checkpoints, TensorBoard logs, saved encoders (put on Drive in Colab)
    "results_dir": "results",      # small metric JSONs, committed to git

    # --- data
    "dataset": "tiny_imagenet",    # tiny_imagenet | cifar100 (transfer: evaluate / finetune on 64x64 CIFAR-100)
    "batch_size": 256,             # for SimCLR the other images in the batch are the negatives
    "train_fraction": 1.0,         # balanced fraction of the 90k train images (0.25 = proxy run)
    "num_workers": 0,              # data is in memory as tensors, workers would only add overhead

    # --- training
    "max_epochs": 100,             # SimCLR runs train for exactly this many epochs, identical across losses
    # Stop rule for fine-tuning (None = off). SimCLR pre-training never uses it, because the handout
    # keeps the number of epochs identical across losses.
    "early_stopping_patience": None,
    "early_stopping_min_delta": 0.0,
    "save_encoder": True,          # pre-training: keep outputs/encoders/<run>.pt and <run>_projector.pt
    "precision": "auto",           # "16-mixed" on GPU, "32-true" on CPU
    "resume": True,                # continue from outputs/checkpoints/<run_name>/last.ckpt if present
    "fast_dev_run": False,         # one batch through every step: a wiring test, not a real run

    # --- SimCLR (mode "pretrain_simclr")
    "latent_dim": 64,              # width of h, the encoder output
    "projector_dim": 128,          # width of z, the projection head output (its hidden layer is 4x wider)
    "learning_rate": 1e-3,         # Adam. In fine-tuning this is the learning rate of the new head
    "loss": "nt_xent",             # nt_xent | nt_logistic | triplet
    "temperature": 0.07,           # tau of nt_xent and nt_logistic
    "margin": 0.2,                 # m of the triplet loss
    "semi_hard": False,            # nt_logistic and triplet: use only semi-hard negatives
    # which augmentations make the two views, from augmentations.AUGMENTATION_ORDER (the lec4 / SimCLR default)
    "augmentations": ["crop", "flip", "color_jitter", "grayscale", "blur"],

    # --- fine-tuning (mode "finetune"). encoder_path None = train from scratch (supervised baseline).
    # train_fraction doubles as the label fraction here: 0.01 / 0.1 / 1.0 of the balanced train set.
    "encoder_learning_rate": 1e-4, # gentle steps for pretrained weights. Set equal to learning_rate for scratch
    "weight_decay": 0.0,

    # --- evaluation (mode "evaluate": measure a trained or random encoder, no training)
    "encoder_path": None,          # outputs/encoders/<run>.pt to evaluate. None = random-init encoder baseline
    "eval_split": "val",           # "val" while tuning. "test" only for the final numbers
    "feature_layer": "conv",       # which layer is h: conv = pooled conv map | bottleneck = the Linear output
    "probe_seeds": [42],           # one linear probe per seed, reported as mean +- std
    "probe_epochs": 50,

    # --- representation monitoring
    "knn_every_n_epochs": 5,       # validation k-NN is logged this often, and always at the last epoch
}


def load_config(yaml_path=None):
    """Return DEFAULTS updated with the values in the YAML file (if given)."""
    config = dict(DEFAULTS)
    if yaml_path is not None:
        with open(yaml_path) as file:
            overrides = yaml.safe_load(file) or {}
        unknown_keys = set(overrides) - set(DEFAULTS)
        if unknown_keys:
            # A typo like "temprature" would otherwise silently run with the default.
            raise ValueError(f"Unknown config keys in {yaml_path}: {sorted(unknown_keys)}")
        config.update(overrides)
    return config
