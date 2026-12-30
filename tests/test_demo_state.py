import numpy as np
import pandas as pd
import pytest

from dengine.data import demo_state
from dengine.data.schema import state_vector


def _fake_states():
    return pd.DataFrame(
        {
            "episode_index": [0, 0, 1, 2],
            "t": [0, 1, 0, 0],
            "agent_pos": [np.array([1.0, 2.0])] * 4,
            "block_pose": [np.array([3.0, 4.0, 0.5])] * 4,
            "fit_residual": [0.0] * 4,
        }
    )


def test_cache_and_filter(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        demo_state, "compute_demo_states", lambda repo_id: calls.append(repo_id) or _fake_states()
    )
    df = demo_state.load_demo_states([2, 0], cache_dir=tmp_path)
    assert list(df["episode_index"]) == [0, 0, 2]
    df = demo_state.load_demo_states(None, cache_dir=tmp_path)  # served from the cache
    assert len(df) == 4 and len(calls) == 1
    agent, block = demo_state.demo_state_arrays(df)
    assert state_vector(agent, block).shape == (4, 6)
    with pytest.raises(KeyError, match="7"):
        demo_state.load_demo_states([7], cache_dir=tmp_path)


@pytest.mark.slow
def test_recovered_poses_reproduce_recorded_frames():
    """D1 accuracy check: re-render the sim at the recovered state and compare to the recorded image."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from dengine.rollout.runner import make_pusht_env

    episodes = [0, 57, 205]
    states = demo_state.load_demo_states(episodes)
    assert states["fit_residual"].max() < 1e-3
    images = LeRobotDataset("lerobot/pusht", episodes=episodes)
    assert len(images) == len(states)

    env = make_pusht_env()
    env.reset(seed=0)
    u = env.unwrapped
    errors = []
    for i in range(0, len(states), 25):  # every 25th frame
        item, row = images[i], states.iloc[i]
        assert int(item["episode_index"]) == row["episode_index"] and int(item["frame_index"]) == row["t"]
        np.testing.assert_allclose(item["observation.state"].numpy(), row["agent_pos"], atol=1e-3)
        u.agent.position = row["agent_pos"].tolist()
        u.block.angle = row["block_pose"][2]  # angle before position: see decisions.md D1
        u.block.position = row["block_pose"][:2].tolist()
        u.space.reindex_shapes_for_body(u.agent)
        u.space.reindex_shapes_for_body(u.block)
        sim = u._render(visualize=False).astype(np.float32)  # (96, 96, 3), 0..255
        recorded = item["observation.image"].permute(1, 2, 0).numpy() * 255  # (3, 96, 96) [0,1] -> HWC
        errors.append(np.abs(sim - recorded).mean())
    env.close()
    # D1: ~0.6/255 from video compression, vs ~5/255 between unrelated frames.
    assert np.median(errors) < 1.5 and max(errors) < 3.0
