"""Rule-based failure typing from simulator state, independent of CLIP (Phase 4).

Input: the episodes and steps tables of `dengine.data.schema`. Output: one row per *failed* episode with a
primary type, any secondary types, and the features the rules were evaluated on (so thresholds can be
re-tuned from the table without re-running anything).

Types (thresholds in `HeuristicsConfig`, docs/taxonomy.md):

- `timeout_low`: max coverage stayed below `timeout_low_max_coverage`; the policy never got close.
- `push_away`: the episode ended more than `push_away_drop` coverage below its peak.
- `wrong_orientation`: at the peak, the block is on the target area (position within `position_near_px`)
  but rotated more than `wrong_orientation_min_deg`: a local optimum where a badly rotated T still covers
  ~0.67 of the target and the policy settles.
- `rotation_error`: at the peak, the angle is off by more than `rotation_min_deg` but at most
  `wrong_orientation_min_deg`, while the position is within `position_near_px` (a fine rotation miss).
- `translation_error`: at the peak, the position is off by more than `translation_min_px` while the angle is
  within `angle_near_deg`.
- `stall`: some window of `stall_window` consecutive steps with little action variation and little block
  motion.

Pose error is measured against gym-pusht's fixed goal pose: position at the block's centre of gravity (so a
pure rotation is not counted as translation), angle wrapped to [-180°, 180°).

Primary type precedence (first that fires wins):

    timeout_low > push_away > wrong_orientation > rotation_error / translation_error > stall > unclassified

Why this order: `timeout_low` makes the pose error at the peak meaningless (the block was never near the
goal). `push_away` is a distinct behaviour that dominates the failure frames (t* to the end), which are
what curation targets. `wrong_orientation` excludes `rotation_error` and `translation_error` by
construction (its angle error is far above `angle_near_deg`). Rotation and translation describe *what* was wrong with the best attempt, which is
more actionable for picking demos than the fact that the policy also stalled. When both rotation and
translation fire, the larger error relative to its own minimum wins (with 1° and 1 px minimums, each costs
roughly the same coverage: ~0.02 per degree, ~0.025 per px; see docs/taxonomy.md). `unclassified` means no
rule fired and is reported rather than forced into a type.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dengine.config import HeuristicsConfig
from dengine.data.geometry import TEE_LOCAL_CORNERS, local_to_world, pose_error

FAILURE_TYPES = (
    "timeout_low",
    "push_away",
    "wrong_orientation",
    "rotation_error",
    "translation_error",
    "stall",
)
UNCLASSIFIED = "unclassified"

FEATURE_COLUMNS = [
    "max_coverage",
    "final_coverage",
    "coverage_drop",
    "pos_err_px",
    "ang_err_deg",
    "longest_stall",
]


def stall_windows(actions: np.ndarray, block_poses: np.ndarray, cfg: HeuristicsConfig) -> np.ndarray:
    """Boolean per window start: are the `cfg.stall_window` steps from there on a stall?

    actions: (T, 2), block_poses: (T, 3) -> (T - W + 1,) bool, empty if the episode is shorter than W.
    A window stalls if the action's spread (root of the summed per-axis variance, px) is below
    `stall_action_std_px` and the block barely moves: the summed per-step displacement of its fastest
    corner is below `stall_block_motion_px`. Corner motion captures rotation and translation in one unit.
    """
    w = cfg.stall_window
    if len(actions) < w:
        return np.zeros(0, dtype=bool)
    corners = local_to_world(block_poses, TEE_LOCAL_CORNERS)  # (T, 8, 2)
    corner_step = np.linalg.norm(np.diff(corners, axis=0), axis=-1).max(axis=1)  # (T-1,) fastest corner
    # Windows over W steps contain W-1 step-to-step displacements.
    motion = np.convolve(corner_step, np.ones(w - 1), mode="valid") if w > 1 else np.zeros(len(actions))
    windows = np.lib.stride_tricks.sliding_window_view(actions, w, axis=0)  # (T-W+1, 2, W)
    action_spread = np.sqrt(windows.var(axis=-1).sum(axis=-1))  # (T-W+1,)
    return (action_spread < cfg.stall_action_std_px) & (motion < cfg.stall_block_motion_px)


def _longest_run(flags: np.ndarray) -> int:
    """Length of the longest run of consecutive True values."""
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def episode_features(episode: pd.Series, steps: pd.DataFrame, cfg: HeuristicsConfig) -> dict[str, float]:
    """Features for one episode. `steps` holds that episode's rows, ordered by t."""
    block = np.stack(steps["block_pose"].to_numpy())  # (T, 3)
    actions = np.stack(steps["action"].to_numpy())  # (T, 2)
    pos_err, ang_err = pose_error(block[episode["t_max_coverage"]])
    stalls = stall_windows(actions, block, cfg)
    # A run of k stalled window starts spans k + W - 1 steps.
    run = _longest_run(stalls)
    return {
        "max_coverage": float(episode["max_coverage"]),
        "final_coverage": float(episode["final_coverage"]),
        "coverage_drop": float(episode["max_coverage"] - episode["final_coverage"]),
        "pos_err_px": float(pos_err[0]),
        "ang_err_deg": float(ang_err[0]),
        "longest_stall": run + cfg.stall_window - 1 if run else 0,
    }


def fired_types(f: dict[str, float], cfg: HeuristicsConfig) -> list[str]:
    """Every type whose rule holds for features `f`, in `FAILURE_TYPES` (precedence) order."""
    on_target = f["pos_err_px"] <= cfg.position_near_px
    rules = {
        "timeout_low": f["max_coverage"] < cfg.timeout_low_max_coverage,
        "push_away": f["coverage_drop"] > cfg.push_away_drop,
        "wrong_orientation": on_target and f["ang_err_deg"] > cfg.wrong_orientation_min_deg,
        "rotation_error": on_target
        and cfg.rotation_min_deg < f["ang_err_deg"] <= cfg.wrong_orientation_min_deg,
        "translation_error": f["pos_err_px"] > cfg.translation_min_px
        and f["ang_err_deg"] <= cfg.angle_near_deg,
        "stall": f["longest_stall"] > 0,
    }
    return [t for t in FAILURE_TYPES if rules[t]]


def primary_type(fired: list[str], f: dict[str, float], cfg: HeuristicsConfig) -> str:
    """Apply the precedence rule from the module docstring."""
    if not fired:
        return UNCLASSIFIED
    primary = fired[0]
    if primary == "rotation_error" and "translation_error" in fired:
        rot = f["ang_err_deg"] / cfg.rotation_min_deg
        trans = f["pos_err_px"] / cfg.translation_min_px
        primary = "rotation_error" if rot >= trans else "translation_error"
    return primary


def classify_failures(episodes: pd.DataFrame, steps: pd.DataFrame, cfg: HeuristicsConfig) -> pd.DataFrame:
    """Type every failed episode in `episodes` (successes are skipped).

    Returns a DataFrame indexed by `episode_id` with `primary` (str), `secondary` (tuple of str, in
    precedence order) and `FEATURE_COLUMNS`. Raises KeyError if a failed episode has no step rows.
    """
    failed = episodes[~episodes["success"].astype(bool)]
    steps = steps[steps["episode_id"].isin(failed["episode_id"])].sort_values(["episode_id", "t"])
    by_episode = dict(tuple(steps.groupby("episode_id", sort=False)))
    rows = []
    for _, ep in failed.iterrows():
        f = episode_features(ep, by_episode[ep["episode_id"]], cfg)
        fired = fired_types(f, cfg)
        primary = primary_type(fired, f, cfg)
        secondary = tuple(t for t in fired if t != primary)
        rows.append({"episode_id": ep["episode_id"], "primary": primary, "secondary": secondary, **f})
    columns = ["episode_id", "primary", "secondary", *FEATURE_COLUMNS]
    return pd.DataFrame(rows, columns=columns).set_index("episode_id")
