"""Rollout logger on a scripted fake env and actor (no simulator, no policy)."""

import functools
import json

import numpy as np
import pytest
from PIL import Image

import dengine.eval
import dengine.rollout.runner as runner
from dengine.config import config_from_dict
from dengine.data import schema
from dengine.rollout.logger import RolloutLogger, frames_to_save, log_rollouts

DEV = 300_000  # dev-seed block start (configs/base.yaml)

# Per-seed coverage scripts. Success iff coverage > 0.95 (terminates); otherwise truncated at the end.
SCRIPTS = {
    DEV + 0: [0.1, 0.5, 0.97],  # success at t=2
    DEV + 1: [0.2, 0.8, 0.6, 0.4, 0.3, 0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1],  # peak t=1, pushed away
    DEV + 2: [0.3, 0.3],  # tie: the first occurrence is t_max
}


class FakeEnv:
    """Pixels encode (seed, t) so tests can check that frame t is the obs returned by step t."""

    def reset(self, seed):
        self.seed, self.t = seed, 0
        return self._obs(), {"pos_agent": [10.0, 20.0], "block_pose": [1.0, 2.0, 0.5]}

    def _obs(self):
        pixels = np.zeros((96, 96, 3), dtype=np.uint8)
        pixels[..., 0] = self.seed - DEV
        pixels[..., 1] = self.t
        return {"pixels": pixels, "agent_pos": np.zeros(2)}

    def step(self, action):
        cov = SCRIPTS[self.seed][self.t]
        self.t += 1
        ok = cov > 0.95
        trunc = self.t == len(SCRIPTS[self.seed]) and not ok
        info = {
            "coverage": cov,
            "is_success": ok,
            "pos_agent": [float(self.t), 0.0],
            "block_pose": [float(self.t), 0.0, 0.1],
        }
        return self._obs(), cov, ok, trunc, info

    def close(self):
        pass


class ConstantActor:
    def reset(self):
        pass

    def __call__(self, raw_obs):
        return np.tile([5.0, 6.0], (len(raw_obs), 1))  # (B, 2)


def _log(tmp_path, batch_size, seeds=tuple(SCRIPTS)):
    logger = RolloutLogger(tmp_path, "baseline", 0, "dev", frame_every=5, tail_every=3)
    results = runner.run_episodes(
        ConstantActor(),
        list(seeds),
        batch_size=batch_size,
        make_env=FakeEnv,
        on_step=logger.on_step,
        on_episode_end=logger.on_episode_end,
    )
    episodes, steps = logger.finish()
    return logger, results, episodes, steps


def test_frames_to_save_regular_tail_and_last():
    assert frames_to_save(12, 1, frame_every=5, tail_every=3) == [0, 1, 4, 5, 7, 10, 11]
    assert frames_to_save(3, 2, frame_every=5, tail_every=3) == [0, 2]
    assert frames_to_save(1, 0, frame_every=10, tail_every=4) == [0]
    with pytest.raises(ValueError):
        frames_to_save(5, 0, frame_every=0, tail_every=1)


@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_tables_match_runner_results_and_pass_schema(tmp_path, batch_size):
    _, results, _, _ = _log(tmp_path, batch_size)
    out = schema.rollout_dir(tmp_path, "baseline_s0", "dev")
    episodes = schema.read_episodes(out / "episodes.parquet")  # validates
    steps = schema.read_steps(out / "steps.parquet")
    schema.validate_consistency(episodes, steps)

    assert list(episodes["env_seed"]) == [r.env_seed for r in results]
    for col in ("success", "max_coverage", "t_max_coverage", "final_coverage", "episode_length"):
        assert list(episodes[col]) == [getattr(r, col) for r in results], col
    assert list(episodes["t_max_coverage"]) == [2, 1, 0]
    assert list(episodes["episode_id"]) == [f"baseline_s0__dev__{s}" for s in SCRIPTS]
    assert set(episodes["run_id"]) == {"baseline_s0"} and set(episodes["seed_set"]) == {"dev"}
    assert list(episodes.iloc[0]["init_agent_pos"]) == [10.0, 20.0]


def test_step_rows_follow_the_time_convention(tmp_path):
    _, _, _, steps = _log(tmp_path, batch_size=3)
    ep1 = steps[steps["episode_id"] == f"baseline_s0__dev__{DEV + 1}"]
    assert list(ep1["t"]) == list(range(12))
    assert list(ep1["coverage"]) == SCRIPTS[DEV + 1]
    # Row t holds the state *after* action t: FakeEnv reports pos_agent x = t + 1 after step t.
    assert [p[0] for p in ep1["agent_pos"]] == [t + 1.0 for t in range(12)]
    assert all(list(a) == [5.0, 6.0] for a in ep1["action"])


def test_frames_written_are_the_post_step_observations(tmp_path):
    logger, _, _, _ = _log(tmp_path, batch_size=2)
    eid = f"baseline_s0__dev__{DEV + 1}"
    saved = sorted(int(p.stem) for p in (tmp_path / "frames" / eid).glob("*.png"))
    assert saved == frames_to_save(12, 1, frame_every=5, tail_every=3)
    for t in saved:
        img = np.asarray(Image.open(schema.frame_path(tmp_path, eid, t)))
        assert img.shape == (96, 96, 3)
        assert img[0, 0, 0] == 1 and img[0, 0, 1] == t + 1  # obs returned by step t has env.t = t + 1
    assert logger.n_frames == sum(1 for _ in (tmp_path / "frames").rglob("*.png"))


def test_rerun_removes_stale_frames(tmp_path):
    eid = f"baseline_s0__dev__{DEV + 2}"
    stale = schema.frame_path(tmp_path, eid, 99)
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"")
    _log(tmp_path, batch_size=3)
    assert not stale.exists()


def test_finish_refuses_unfinished_episodes(tmp_path):
    logger = RolloutLogger(tmp_path, "baseline", 0, "dev", frame_every=5, tail_every=3)
    logger.on_step(
        DEV,
        0,
        np.zeros(2),
        FakeEnv().reset(DEV)[0],
        {"pos_agent": [0, 0], "block_pose": [0, 0, 0], "coverage": 0.1},
    )
    with pytest.raises(RuntimeError, match="never finished"):
        logger.finish()


# ---- log_rollouts: seed-set guard and skip/mismatch behaviour, with the policy and sim faked out


@pytest.fixture
def fake_sim(monkeypatch):
    monkeypatch.setattr(dengine.eval, "load_actor", lambda *a, **k: ConstantActor())
    monkeypatch.setattr(runner, "run_episodes", functools.partial(runner.run_episodes, make_env=FakeEnv))


def _cfg(tmp_path):
    return config_from_dict({"paths": {"runs_dir": str(tmp_path)}, "eval": {"batch_size": 2}})


def _run(cfg, tmp_path, seeds, seed_set="dev"):
    return log_rollouts(
        cfg, "ckpt", seeds, exp_dir=tmp_path, arm="baseline", train_seed=0, seed_set=seed_set, device="cpu"
    )


def test_log_rollouts_writes_meta_and_skips_identical_rerun(tmp_path, fake_sim, monkeypatch):
    cfg = _cfg(tmp_path)
    meta = _run(cfg, tmp_path, list(SCRIPTS))
    assert meta["success_rate"] == pytest.approx(1 / 3) and meta["batch_size"] == 2
    assert meta["env_seeds"] == list(SCRIPTS) and meta["sampler"] == "ddpm100"
    on_disk = json.loads((schema.rollout_dir(tmp_path, "baseline_s0", "dev") / "meta.json").read_text())
    assert on_disk == meta and "skipped" not in meta

    def fail(*a, **k):
        raise AssertionError("should have skipped")

    monkeypatch.setattr(dengine.eval, "load_actor", fail)
    assert _run(cfg, tmp_path, list(SCRIPTS)) == {**meta, "skipped": True}


def test_log_rollouts_refuses_to_overwrite_with_different_inputs(tmp_path, fake_sim):
    cfg = _cfg(tmp_path)
    _run(cfg, tmp_path, list(SCRIPTS))
    with pytest.raises(RuntimeError, match="different inputs"):
        _run(cfg, tmp_path, [DEV, DEV + 1])


def test_log_rollouts_rejects_empty_seed_list(tmp_path, fake_sim):
    with pytest.raises(ValueError, match="no env seeds"):
        _run(_cfg(tmp_path), tmp_path, [])


def test_log_rollouts_rejects_seeds_outside_the_named_set(tmp_path, fake_sim):
    with pytest.raises(ValueError, match="not in the 'selection' block"):
        _run(_cfg(tmp_path), tmp_path, list(SCRIPTS), seed_set="selection")


@pytest.mark.slow
def test_real_sim_logged_rollout_is_schema_valid(tmp_path, monkeypatch):
    """Two real gym-pusht episodes with a scripted actor (no policy): validates and saves real frames."""
    monkeypatch.setattr(dengine.eval, "load_actor", lambda *a, **k: ConstantActor())
    cfg = config_from_dict({"paths": {"runs_dir": str(tmp_path)}, "eval": {"batch_size": 2}})
    meta = _run(cfg, tmp_path, [DEV, DEV + 1])
    assert meta["n_frames"] > 0
    out = schema.rollout_dir(tmp_path, "baseline_s0", "dev")
    episodes = schema.read_episodes(out / "episodes.parquet")
    schema.validate_consistency(episodes, schema.read_steps(out / "steps.parquet"))
    eid = episodes["episode_id"].iloc[0]
    assert np.asarray(Image.open(schema.frame_path(tmp_path, eid, 0))).shape == (96, 96, 3)
