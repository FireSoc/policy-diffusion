import json
from pathlib import Path

import pytest

from dengine.config import config_from_dict
from dengine.splits import make_split
from dengine.train import PUSHT_POLICY_ARGS, arm_episodes, build_train_command


@pytest.fixture
def cfg(tmp_path):
    return config_from_dict({"name": "t", "paths": {"runs_dir": str(tmp_path)}, "data": {"budget": 3}})


def test_train_command_pins_recipe_and_seed(cfg):
    cmd = build_train_command(cfg, Path("ds"), "local/x", Path("out/seed1"), train_seed=1, device="cuda")
    assert cmd[0] == "lerobot-train"
    for arg in PUSHT_POLICY_ARGS:
        assert arg in cmd
    assert "--seed=1" in cmd and "--policy.device=cuda" in cmd
    assert "--dataset.root=ds" in cmd and "--eval_steps=0" in cmd
    assert f"--steps={cfg.train.steps}" in cmd and "--batch_size=64" in cmd


def test_extra_args_appended(tmp_path):
    c = config_from_dict({"train": {"extra_args": ["--policy.use_amp=true"]}})
    assert build_train_command(c, Path("d"), "r", Path("o/s0"), 0, "cpu")[-1] == "--policy.use_amp=true"


def test_baseline_uses_initial_set(cfg):
    split = make_split(cfg, 206)
    assert arm_episodes(cfg, "baseline", split) == list(split.init)


def _write_selection(cfg, arm, ids):
    p = cfg.exp_dir / "selections" / f"{arm}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"episode_ids": ids}))


def test_arm_adds_selected_pool_episodes(cfg):
    split = make_split(cfg, 206)
    chosen = list(split.pool[:3])
    _write_selection(cfg, "random", chosen)
    eps = arm_episodes(cfg, "random", split)
    assert sorted(eps) == sorted(list(split.init) + chosen)


def test_arm_rejects_non_pool_or_wrong_budget(cfg):
    split = make_split(cfg, 206)
    _write_selection(cfg, "random", [split.init[0], *split.pool[:2]])
    with pytest.raises(ValueError, match="outside the retrieval pool"):
        arm_episodes(cfg, "random", split)
    _write_selection(cfg, "random", list(split.pool[:2]))
    with pytest.raises(ValueError, match="exactly 3"):
        arm_episodes(cfg, "random", split)


def test_missing_selection_raises(cfg):
    with pytest.raises(FileNotFoundError):
        arm_episodes(cfg, "targeted_clip", make_split(cfg, 206))


def test_checkpoint_path_and_is_step_checkpoint_complete(cfg):
    from dengine.train import checkpoint_path, is_step_checkpoint_complete, run_dir

    out = run_dir(cfg, "baseline", 0)
    assert checkpoint_path(cfg, "baseline", 0, step=100000) == (
        out / "checkpoints" / "100000" / "pretrained_model"
    )
    assert not is_step_checkpoint_complete(out, 100000)

    ckpt = out / "checkpoints" / "100000"
    (ckpt / "pretrained_model").mkdir(parents=True)
    (ckpt / "training_state").mkdir(parents=True)
    (ckpt / "pretrained_model" / "model.safetensors").write_bytes(b"ok")
    (ckpt / "training_state" / "training_step.json").write_text("{}")
    # Still False until `last` symlink reaches >= 100000
    assert not is_step_checkpoint_complete(out, 100000)

    (out / "checkpoints" / "last").symlink_to("100000")
    assert is_step_checkpoint_complete(out, 100000)
