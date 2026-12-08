import uuid

import numpy as np
import pandas as pd
import pytest
from synthetic_rollouts import EPISODES, RUN_ID, make_experiment, make_pool_frames, saved_ts

from dengine.analysis.fo_ingest import (
    dataset_name,
    is_failure_frame,
    pool_frame_path,
    pool_frame_table,
    rollout_frame_table,
)
from dengine.config import config_from_dict
from dengine.data.schema import EPISODE_SCHEMA, frame_path, make_episode_id, read_steps, rollout_dir


def _plain(values: pd.Series) -> list:
    """Series of scalars or arrays -> plain Python list, so list-valued columns compare with ==."""
    return [np.asarray(v).tolist() for v in values]


@pytest.fixture
def exp(tmp_path):
    exp_dir = tmp_path / "exp"
    return exp_dir, make_experiment(exp_dir)


def test_rollout_frame_table_has_one_row_per_saved_frame(exp):
    exp_dir, episodes = exp
    frames = rollout_frame_table(exp_dir)
    assert len(frames) == sum(len(saved_ts(cov)) for *_, cov, _ in EPISODES)
    assert frames["frame_key"].is_unique
    assert set(frames["seed_set"]) == {"selection", "eval"}  # both rollout dirs discovered

    eid = make_episode_id(RUN_ID, "selection", 200_001)
    ep = frames[frames["episode_id"] == eid]
    assert ep["t"].tolist() == saved_ts(EPISODES[1][2])
    assert ep["frame_key"].iloc[0] == f"frames/{eid}/0000.png"
    assert ep["filepath"].iloc[0] == str(frame_path(exp_dir, eid, 0).resolve())


def test_rollout_frame_table_carries_episode_and_step_fields(exp):
    exp_dir, episodes = exp
    frames = rollout_frame_table(exp_dir)
    # Episode metadata is copied onto every frame unchanged.
    for name in EPISODE_SCHEMA.names[1:]:  # [0] is episode_id, the join key itself
        per_episode = frames.groupby("episode_id")[name].first()
        expected = episodes.set_index("episode_id").loc[per_episode.index, name]
        assert _plain(per_episode) == _plain(expected), name
    # Step fields come from the step row with the same t.
    steps = read_steps(rollout_dir(exp_dir, RUN_ID, "selection") / "steps.parquet")
    merged = frames.merge(steps, on=["episode_id", "t"], suffixes=("", "_step"))
    assert len(merged) == (frames["seed_set"] == "selection").sum()
    assert np.allclose(merged["coverage"], merged["coverage_step"])
    assert [list(v) for v in merged["block_pose"]] == [list(v) for v in merged["block_pose_step"]]


def test_failure_frames_are_failed_episodes_from_peak_on(exp):
    exp_dir, _ = exp
    frames = rollout_frame_table(exp_dir)
    expected = ~frames["success"] & (frames["t"] >= frames["t_max_coverage"])
    assert frames["is_failure_frame"].tolist() == expected.tolist()
    success_eid = make_episode_id(RUN_ID, "selection", 200_000)
    assert not frames.loc[frames["episode_id"] == success_eid, "is_failure_frame"].any()
    # Episode 200_002 peaks at t=5: frames 5, 6, 7 are failure frames, earlier saved frames are not.
    ep = frames[frames["episode_id"] == make_episode_id(RUN_ID, "selection", 200_002)]
    assert ep.loc[ep["is_failure_frame"], "t"].tolist() == [5, 6, 7]


def test_is_failure_frame_logic():
    success = pd.Series([True, False, False, False])
    t = pd.Series([9, 2, 3, 4])
    t_max = pd.Series([0, 3, 3, 3])
    assert is_failure_frame(success, t, t_max).tolist() == [False, False, True, True]


def test_frame_without_step_row_raises(exp):
    exp_dir, _ = exp
    eid = make_episode_id(RUN_ID, "eval", 100_000)
    frame_path(exp_dir, eid, 99).write_bytes(frame_path(exp_dir, eid, 0).read_bytes())
    with pytest.raises(ValueError, match="without a step row"):
        rollout_frame_table(exp_dir)


def test_no_rollouts_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        rollout_frame_table(tmp_path)


def test_pool_frame_table_layout(tmp_path):
    make_pool_frames(tmp_path, {7: 3, 12: 2})
    table = pool_frame_table(tmp_path, (12, 7))
    assert table["episode_id"].tolist() == [7, 7, 7, 12, 12]
    assert table["t"].tolist() == [0, 1, 2, 0, 1]
    assert table["frame_key"].iloc[3] == "pool_frames/012/0000.png"
    assert pool_frame_path(tmp_path, 12, 1).as_posix().endswith("pool_frames/012/0001.png")
    with pytest.raises(FileNotFoundError, match="pool episode 99"):
        pool_frame_table(tmp_path, (7, 99))


def test_dataset_names_are_namespaced():
    assert dataset_name("pilot", "rollouts") == "dengine__pilot__rollouts"
    with pytest.raises(ValueError):
        dataset_name("pilot", "frames")


# ---- needs a real FiftyOne database or the dataset download -----------------------------------------


@pytest.fixture
def fo_cfg(tmp_path):
    """A config with a unique experiment name; deletes its FiftyOne datasets afterwards."""
    import fiftyone as fo

    cfg = config_from_dict({"name": f"pytest_{uuid.uuid4().hex[:8]}", "paths": {"runs_dir": str(tmp_path)}})
    yield cfg
    for kind in ("rollouts", "pool"):
        if fo.dataset_exists(dataset_name(cfg.name, kind)):
            fo.delete_dataset(dataset_name(cfg.name, kind))


@pytest.mark.slow
def test_ingest_rollouts_into_fiftyone(fo_cfg):
    from dengine.analysis.fo_ingest import ingest_rollouts

    make_experiment(fo_cfg.exp_dir)
    frames = rollout_frame_table(fo_cfg.exp_dir)
    ds = ingest_rollouts(fo_cfg)
    assert ds.persistent and len(ds) == len(frames)
    assert sorted(ds.values("frame_key")) == sorted(frames["frame_key"])
    assert ds.count_values("is_failure_frame")[True] == frames["is_failure_frame"].sum()
    sample = ds.match({"episode_id": make_episode_id(RUN_ID, "selection", 200_001), "t": 3}).first()
    assert sample["coverage"] == pytest.approx(0.6) and sample["is_failure_frame"]
    assert sample["init_block_pose"] == [200.0, 300.0, 0.5]
    assert len(ds.load_saved_view("by_episode")) == frames["episode_id"].nunique()

    ds2 = ingest_rollouts(fo_cfg)  # re-ingest overwrites rather than duplicating
    assert len(ds2) == len(frames)


@pytest.mark.slow
def test_extract_real_pool_frames(tmp_path):
    from PIL import Image

    from dengine.analysis.fo_ingest import extract_pool_frames

    n = extract_pool_frames(tmp_path, "lerobot/pusht", (3, 8))
    table = pool_frame_table(tmp_path, (3, 8))
    assert n == len(table) and set(table["episode_id"]) == {3, 8}
    assert np.asarray(Image.open(table["filepath"].iloc[0])).shape == (96, 96, 3)
    assert extract_pool_frames(tmp_path, "lerobot/pusht", (3, 8)) == 0  # second call skips
