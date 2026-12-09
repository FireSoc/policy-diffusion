import numpy as np
import pandas as pd
import pytest

from dengine.data.schema import (
    EPISODE_SCHEMA,
    STEP_SCHEMA,
    frame_path,
    make_episode_id,
    make_run_id,
    read_episodes,
    read_steps,
    rollout_dir,
    state_vector,
    validate_consistency,
    validate_episodes,
    validate_steps,
    write_table,
)


def _synthetic(n_steps=(4, 3)):
    """Two episodes: the first succeeds, the second regresses after its peak."""
    run_id = make_run_id("baseline", 0)
    coverages = [[0.2, 0.6, 0.97, 0.97][: n_steps[0]], [0.1, 0.5, 0.3][: n_steps[1]]]
    episodes, steps = [], []
    for k, cov in enumerate(coverages):
        eid = make_episode_id(run_id, "selection", 200_000 + k)
        episodes.append(
            dict(
                episode_id=eid,
                run_id=run_id,
                arm="baseline",
                train_seed=0,
                env_seed=200_000 + k,
                seed_set="selection",
                success=max(cov) > 0.95,
                max_coverage=max(cov),
                t_max_coverage=int(np.argmax(cov)),
                final_coverage=cov[-1],
                episode_length=len(cov),
                init_agent_pos=[100.0, 100.0],
                init_block_pose=[256.0, 256.0, 0.5],
            )
        )
        for t, c in enumerate(cov):
            steps.append(
                dict(
                    episode_id=eid,
                    t=t,
                    agent_pos=[100.0 + t, 100.0],
                    block_pose=[256.0, 256.0, 0.5],
                    action=[101.0 + t, 100.0],
                    coverage=c,
                )
            )
    return pd.DataFrame(episodes), pd.DataFrame(steps)


def test_valid_tables_roundtrip(tmp_path):
    episodes, steps = _synthetic()
    validate_episodes(episodes)
    validate_steps(steps)
    validate_consistency(episodes, steps)

    d = rollout_dir(tmp_path, "baseline_s0", "selection")
    write_table(episodes, EPISODE_SCHEMA, d / "episodes.parquet")
    write_table(steps, STEP_SCHEMA, d / "steps.parquet")
    ep2, st2 = read_episodes(d / "episodes.parquet"), read_steps(d / "steps.parquet")
    assert list(ep2.columns) == EPISODE_SCHEMA.names
    assert list(st2["agent_pos"].iloc[1]) == [101.0, 100.0]
    validate_consistency(ep2, st2)


def test_ids_and_paths():
    eid = make_episode_id("random_s2", "eval", 100_007)
    assert eid == "random_s2__eval__100007"
    assert frame_path("runs/x", eid, 7).as_posix() == "runs/x/frames/random_s2__eval__100007/0007.png"
    with pytest.raises(ValueError):
        make_episode_id("random_s2", "train", 1)


def test_state_vector():
    v = state_vector([[1.0, 2.0]], [[3.0, 4.0, np.pi / 2]])
    np.testing.assert_allclose(v, [[1.0, 2.0, 3.0, 4.0, 1.0, 0.0]], atol=1e-12)
    assert state_vector(np.zeros((5, 2)), np.zeros((5, 3))).shape == (5, 6)
    with pytest.raises(ValueError):
        state_vector(np.zeros((2, 2)), np.zeros((3, 3)))


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda e: e.drop(columns="arm"), "missing"),
        (lambda e: e.assign(seed_set="train"), "seed_set"),
        (lambda e: e.assign(max_coverage=1.5), "coverage"),
        (lambda e: e.assign(success=True), "success"),
        (lambda e: e.assign(t_max_coverage=99), "t_max_coverage"),
        (lambda e: e.assign(final_coverage=e["max_coverage"] + 0.01), "final_coverage exceeds"),
        (lambda e: e.assign(episode_length=0, t_max_coverage=0), "episode_length"),
        (lambda e: e.assign(init_block_pose=[[1.0, 2.0]] * len(e)), "init_block_pose"),
        (lambda e: pd.concat([e, e.iloc[:1]]), "duplicate"),
    ],
)
def test_invalid_episodes(mutate, match):
    episodes, _ = _synthetic()
    with pytest.raises(ValueError, match=match):
        validate_episodes(mutate(episodes))


def test_invalid_steps():
    _, steps = _synthetic()
    with pytest.raises(ValueError, match="in order"):
        validate_steps(steps.drop(index=1))
    with pytest.raises(ValueError, match="coverage"):
        validate_steps(steps.assign(coverage=-0.1))


def test_inconsistent_tables():
    episodes, steps = _synthetic()
    with pytest.raises(ValueError, match="episode_length"):
        validate_consistency(episodes.assign(episode_length=[4, 5]), steps)
    with pytest.raises(ValueError, match="max_coverage disagrees"):
        validate_consistency(episodes.assign(max_coverage=[0.97, 0.4]), steps)
    with pytest.raises(ValueError, match="final_coverage disagrees"):
        validate_consistency(episodes.assign(final_coverage=[0.97, 0.2]), steps)
    with pytest.raises(ValueError, match="different"):
        validate_consistency(episodes, steps[steps["t"] < 99].iloc[:4])
