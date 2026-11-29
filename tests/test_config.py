import pytest

from dengine.config import ExperimentConfig, config_from_dict, load_config, save_config

BASE = "configs/base.yaml"


def test_base_yaml_matches_dataclass_defaults():
    # base.yaml documents the defaults; they should not drift from the code.
    cfg = load_config(BASE)
    assert cfg == ExperimentConfig()


def test_experiment_overrides_merge_deeply():
    cfg = load_config(BASE, "configs/experiment/smoke.yaml")
    assert cfg.name == "smoke"
    assert cfg.data.n_init == 10
    assert cfg.data.budget == 25  # untouched key keeps base value
    assert cfg.train.seeds == (0,)


def test_unknown_key_raises():
    with pytest.raises(ValueError, match=r"config\.train.*stepz"):
        config_from_dict({"train": {"stepz": 1}})


def test_hash_stable_and_sensitive(tmp_path):
    a = load_config(BASE)
    save_config(a, tmp_path / "c.yaml")
    b = load_config(tmp_path / "c.yaml")
    assert a == b and a.hash() == b.hash()
    c = config_from_dict({"data": {"n_init": 51}})
    assert c.hash() != a.hash()
