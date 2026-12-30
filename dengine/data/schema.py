"""Rollout record schemas: the contract between the rollout logger (Phase 2) and all analysis (Phases 3-5).

Layout under an experiment dir (`runs/<exp>/`):

    rollouts/<run_id>/<seed_set>/episodes.parquet   one row per episode   (EPISODE_SCHEMA)
    rollouts/<run_id>/<seed_set>/steps.parquet      one row per env step  (STEP_SCHEMA)
    frames/<episode_id>/<t:04d>.png                 saved frames (a subset of steps)

Time convention: step row `t` describes the env *after* action `t` was applied. `agent_pos`, `block_pose`
and `coverage` come from the info returned by that env step, `action` is the action that was applied, and
frame `t` is the observation image returned by that step. So `t` ranges over 0..episode_length-1, and
`t_max_coverage` (from the runner) indexes the same rows. The pre-action reset state is stored once per
episode as `init_agent_pos` / `init_block_pose`.

Units: positions and actions are gym-pusht sim pixels (0..512); `block_pose` is the pymunk body origin and
angle `[x, y, theta]` in radians, the same convention as demo poses recovered from `pusht_keypoints`
(docs/decisions.md D1).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

SEED_SETS = ("eval", "selection", "dev")

_vec = pa.list_(pa.float64())

EPISODE_SCHEMA = pa.schema(
    [
        ("episode_id", pa.string()),
        ("run_id", pa.string()),  # e.g. "baseline_s0" (arm + training seed)
        ("arm", pa.string()),
        ("train_seed", pa.int64()),
        ("env_seed", pa.int64()),
        ("seed_set", pa.string()),  # one of SEED_SETS
        ("success", pa.bool_()),
        ("max_coverage", pa.float64()),
        ("t_max_coverage", pa.int64()),
        ("final_coverage", pa.float64()),
        ("episode_length", pa.int64()),
        ("init_agent_pos", _vec),  # [x, y]
        ("init_block_pose", _vec),  # [x, y, theta]
    ]
)

STEP_SCHEMA = pa.schema(
    [
        ("episode_id", pa.string()),
        ("t", pa.int64()),
        ("agent_pos", _vec),  # [x, y] after action t
        ("block_pose", _vec),  # [x, y, theta] after action t
        ("action", _vec),  # [x, y] target position applied at step t
        ("coverage", pa.float64()),  # after action t, in [0, 1]
    ]
)

_VEC_LEN = {"init_agent_pos": 2, "init_block_pose": 3, "agent_pos": 2, "block_pose": 3, "action": 2}


# ---- identifiers and paths -------------------------------------------------------------------------


def make_run_id(arm: str, train_seed: int) -> str:
    return f"{arm}_s{train_seed}"


def make_episode_id(run_id: str, seed_set: str, env_seed: int) -> str:
    """Unique within an experiment, and safe as a directory name."""
    if seed_set not in SEED_SETS:
        raise ValueError(f"seed_set must be one of {SEED_SETS}, got {seed_set!r}")
    return f"{run_id}__{seed_set}__{env_seed}"


def rollout_dir(exp_dir: str | Path, run_id: str, seed_set: str) -> Path:
    return Path(exp_dir) / "rollouts" / run_id / seed_set


def frame_path(exp_dir: str | Path, episode_id: str, t: int) -> Path:
    return Path(exp_dir) / "frames" / episode_id / f"{t:04d}.png"


# ---- state vectors -----------------------------------------------------------------------------------


def state_vector(agent_pos: np.ndarray, block_pose: np.ndarray) -> np.ndarray:
    """`[agent_x, agent_y, block_x, block_y, sin θ, cos θ]` for nearest-neighbour search in state space.

    agent_pos: (N, 2), block_pose: (N, 3) -> (N, 6). sin/cos avoid the wrap-around at ±π. Per-dimension
    normalisation is the selector's job, since it depends on which frames are being compared.
    """
    agent_pos = np.asarray(agent_pos, dtype=np.float64).reshape(-1, 2)
    block_pose = np.asarray(block_pose, dtype=np.float64).reshape(-1, 3)
    if len(agent_pos) != len(block_pose):
        raise ValueError(f"length mismatch: {len(agent_pos)} agent rows vs {len(block_pose)} block rows")
    theta = block_pose[:, 2]
    return np.column_stack([agent_pos, block_pose[:, :2], np.sin(theta), np.cos(theta)])


# ---- I/O and validation ------------------------------------------------------------------------------


def write_table(df: pd.DataFrame, schema: pa.Schema, path: str | Path) -> None:
    """Write with the exact schema types. Does not validate: call the matching `validate_*` first."""
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df[schema.names], schema=schema, preserve_index=False)
    pq.write_table(table, path)


def read_episodes(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    validate_episodes(df)
    return df


def read_steps(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    validate_steps(df)
    return df


def _check_columns(df: pd.DataFrame, schema: pa.Schema, what: str) -> None:
    missing = set(schema.names) - set(df.columns)
    if missing:
        raise ValueError(f"{what}: missing columns {sorted(missing)}")
    for col, n in _VEC_LEN.items():
        if col in df.columns and not df[col].map(lambda v, n=n: v is not None and len(v) == n).all():
            raise ValueError(f"{what}: every {col!r} must have length {n}")


def _check_coverage(values: pd.Series, what: str) -> None:
    if not values.between(0.0, 1.0).all():
        raise ValueError(f"{what}: coverage outside [0, 1]")


def validate_episodes(df: pd.DataFrame, success_threshold: float = 0.95) -> None:
    """Raise ValueError if `df` is not a valid episodes table."""
    _check_columns(df, EPISODE_SCHEMA, "episodes")
    if df["episode_id"].duplicated().any():
        raise ValueError("episodes: duplicate episode_id")
    if not df["seed_set"].isin(SEED_SETS).all():
        raise ValueError(f"episodes: seed_set must be one of {SEED_SETS}")
    for col in ("max_coverage", "final_coverage"):
        _check_coverage(df[col], f"episodes.{col}")
    if (df["final_coverage"] > df["max_coverage"] + 1e-9).any():
        raise ValueError("episodes: final_coverage exceeds max_coverage")
    if (df["episode_length"] < 1).any():
        raise ValueError("episodes: episode_length must be >= 1")
    if not ((df["t_max_coverage"] >= 0) & (df["t_max_coverage"] < df["episode_length"])).all():
        raise ValueError("episodes: t_max_coverage must lie in [0, episode_length)")
    # gym-pusht: success iff coverage > threshold at some step (docs/decisions.md D4).
    if not (df["success"] == (df["max_coverage"] > success_threshold)).all():
        raise ValueError("episodes: success disagrees with max_coverage > threshold")


def validate_steps(df: pd.DataFrame) -> None:
    """Raise ValueError if `df` is not a valid steps table (per-episode t must be 0..n-1, in order)."""
    _check_columns(df, STEP_SCHEMA, "steps")
    _check_coverage(df["coverage"], "steps.coverage")
    for episode_id, t in df.groupby("episode_id", sort=False)["t"]:
        if not np.array_equal(t.to_numpy(), np.arange(len(t))):
            raise ValueError(f"steps: t for {episode_id!r} is not 0..{len(t) - 1} in order")


def validate_consistency(episodes: pd.DataFrame, steps: pd.DataFrame) -> None:
    """Cross-check the two tables: same episodes, and per-episode summaries match the step rows."""
    if set(episodes["episode_id"]) != set(steps["episode_id"]):
        raise ValueError("episodes and steps cover different episode_ids")
    g = steps.groupby("episode_id")
    summary = pd.DataFrame(
        {
            "length": g.size(),
            "max_cov": g["coverage"].max(),
            "final_cov": g["coverage"].last(),
        }
    )
    ep = episodes.set_index("episode_id").loc[summary.index]
    if not (ep["episode_length"] == summary["length"]).all():
        raise ValueError("episode_length disagrees with the number of step rows")
    if not np.allclose(ep["max_coverage"], summary["max_cov"]):
        raise ValueError("max_coverage disagrees with the step rows")
    if not np.allclose(ep["final_coverage"], summary["final_cov"]):
        raise ValueError("final_coverage disagrees with the step rows")
