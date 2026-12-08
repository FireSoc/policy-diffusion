"""Per-frame simulator state (agent position, block pose) for lerobot/pusht demos (docs/decisions.md D1).

`lerobot/pusht` stores no block pose, but `lerobot/pusht_keypoints` is frame-aligned with it and stores the
T's 8 world-frame corners. A rigid fit of the T's local corners to them recovers `[x, y, theta]` in the
same convention as rollout `block_pose` (pymunk body origin + angle), so `schema.state_vector` applies to
demo and rollout states alike.

Time convention differs from rollouts: demo frame `t` is the observation the demonstrator saw *before*
action `t` (LeRobot's convention), whereas rollout step `t` is the state *after* action `t`. For
nearest-neighbour search over states this does not matter; for anything that pairs states with actions
it does.

Loading the dataset takes ~30 s, so results can be cached as parquet (`cache_dir`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dengine.data.geometry import fit_pose

DEFAULT_REPO_ID = "lerobot/pusht_keypoints"

# The Kabsch fit on the stored float32 corners is exact up to rounding (D1: <= 6e-5 px). A larger
# residual means the keypoint layout no longer matches the T, so fail loudly rather than return poses.
MAX_FIT_RESIDUAL_PX = 1e-2

COLUMNS = ["episode_index", "t", "agent_pos", "block_pose", "fit_residual"]


def compute_demo_states(repo_id: str = DEFAULT_REPO_ID) -> pd.DataFrame:
    """Recover agent position and block pose for every frame of every demo.

    Returns one row per frame with columns `COLUMNS`: `episode_index` (the lerobot episode id, as used in
    `split.json`), `t` (frame index within the episode), `agent_pos` [x, y], `block_pose` [x, y, theta]
    with theta in (-π, π], and the fit residual in px.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    # Numpy format reads whole columns from the arrow table without decoding any video.
    table = LeRobotDataset(repo_id).hf_dataset.with_format("numpy")
    corners = np.asarray(table["observation.environment_state"], dtype=np.float64)  # (F, 16)
    poses, resid = fit_pose(corners.reshape(-1, 8, 2))  # (F, 3), (F,)
    if resid.max() > MAX_FIT_RESIDUAL_PX:
        raise ValueError(f"block pose fit residual {resid.max():.3g} px exceeds {MAX_FIT_RESIDUAL_PX} px")
    agent = np.asarray(table["observation.state"], dtype=np.float64)  # (F, 2)
    df = pd.DataFrame(
        {
            "episode_index": np.asarray(table["episode_index"], dtype=np.int64),
            "t": np.asarray(table["frame_index"], dtype=np.int64),
            "agent_pos": list(agent),
            "block_pose": list(poses),
            "fit_residual": resid,
        }
    )
    return df.sort_values(["episode_index", "t"], ignore_index=True)


def _cache_path(cache_dir: str | Path, repo_id: str) -> Path:
    return Path(cache_dir) / f"demo_states__{repo_id.replace('/', '__')}.parquet"


def load_demo_states(
    episode_ids: list[int] | tuple[int, ...] | None = None,
    *,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Demo states for `episode_ids` (all episodes if None), computed once and cached under `cache_dir`.

    Rows are ordered by (episode_index, t). Raises KeyError if an id is not in the dataset.
    """
    path = _cache_path(cache_dir, repo_id) if cache_dir is not None else None
    if path is not None and path.exists():
        df = pd.read_parquet(path)
    else:
        df = compute_demo_states(repo_id)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=False)
    if episode_ids is None:
        return df
    wanted = sorted({int(e) for e in episode_ids})
    missing = set(wanted) - set(df["episode_index"].unique())
    if missing:
        raise KeyError(f"episodes not in {repo_id}: {sorted(missing)}")
    return df[df["episode_index"].isin(wanted)].reset_index(drop=True)


def demo_state_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Stack the list columns into `(agent_pos (N, 2), block_pose (N, 3))` for `schema.state_vector`."""
    return np.stack(df["agent_pos"].to_numpy()), np.stack(df["block_pose"].to_numpy())
