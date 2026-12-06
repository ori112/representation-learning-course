"""Checks for config.py and the YAML files. Run from midterm_partB/:  uv run python tests/test_config.py"""
import glob
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from augmentations import AUGMENTATION_ORDER  # noqa: E402
from config import DEFAULTS, load_config  # noqa: E402


def test_a_typo_in_a_yaml_key_is_rejected():
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as file:
        file.write("temprature: 0.1\n")
    try:
        load_config(file.name)
    except ValueError as error:
        assert "temprature" in str(error)
        print("ok  an unknown key (typo) raises an error that names it")
    else:
        raise AssertionError("a misspelled key must not be accepted silently")
    finally:
        os.remove(file.name)


def test_defaults_come_from_lec4_and_the_handout():
    assert DEFAULTS["learning_rate"] == 1e-3 and DEFAULTS["latent_dim"] == 64 and DEFAULTS["projector_dim"] == 128
    assert DEFAULTS["batch_size"] == 256 and DEFAULTS["temperature"] == 0.07 and DEFAULTS["margin"] == 0.2
    assert DEFAULTS["augmentations"] == ["crop", "flip", "color_jitter", "grayscale", "blur"]
    assert DEFAULTS["early_stopping_patience"] is None, "SimCLR epochs are identical across losses, so no stop rule by default"
    print("ok  defaults are the lec4 values: Adam 1e-3, latent 64, projector 128, batch 256, tau 0.07, margin 0.2")


def test_every_config_file_is_valid():
    paths = sorted(glob.glob("configs/**/*.yaml", recursive=True))
    assert paths, "no configs found: run from midterm_partB/"
    for path in paths:
        config = load_config(path)
        assert config["run_name"] == os.path.basename(path)[:-5], f"{path}: run_name must equal the file name"
        assert config["mode"] in ("pretrain_simclr", "finetune", "evaluate"), path
        assert set(config["augmentations"]) <= set(AUGMENTATION_ORDER), path
        if config["mode"] == "pretrain_simclr":  # the name must be one the loss dispatcher knows
            assert config["loss"] in ("nt_xent", "nt_logistic", "triplet"), path
    print(f"ok  all {len(paths)} config files load, and each run_name equals its file name")


if __name__ == "__main__":
    for test in (test_a_typo_in_a_yaml_key_is_rejected, test_defaults_come_from_lec4_and_the_handout, test_every_config_file_is_valid):
        print(f"\n== {test.__name__}")
        test()
    print("\nALL CONFIG TESTS PASSED")
