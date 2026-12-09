"""In-memory episodes/steps tables with goal-relative block poses (for the Phase 4 heuristics).

Follows `dengine.data.schema`. For on-disk experiments with frames, see `synthetic_rollouts.py`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dengine.data.geometry import GOAL_POSE, TEE_LOCAL_COG
from dengine.data.schema import make_episode_id, make_run_id


def pose_near_goal(dx: float = 0.0, dy: float = 0.0, dtheta_deg: float = 0.0) -> list[float]:
    """Block pose whose CoG is offset by (dx, dy) px from the goal's CoG and whose angle is off by dtheta."""
    theta = GOAL_POSE[2] + np.radians(dtheta_deg)

    def rot(a):
        return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    goal_cog = GOAL_POSE[:2] + rot(GOAL_POSE[2]) @ TEE_LOCAL_COG
    origin = goal_cog + np.array([dx, dy]) - rot(theta) @ TEE_LOCAL_COG
    return [float(origin[0]), float(origin[1]), float(theta)]


def busy_actions(n: int, seed: int = 0) -> np.ndarray:
    """Actions that jump around (spread ~50 px), so no window looks like a stall."""
    return 256 + 50 * np.random.default_rng(seed).standard_normal((n, 2))


def make_episode(
    env_seed: int,
    coverage: list[float],
    block_poses: list[list[float]] | np.ndarray,
    actions: np.ndarray | None = None,
) -> tuple[dict, list[dict]]:
    """One episode row plus its step rows. `block_poses` and `actions` have one entry per step."""
    n = len(coverage)
    actions = busy_actions(n, env_seed) if actions is None else np.asarray(actions, dtype=float)
    assert len(block_poses) == n and len(actions) == n
    run_id = make_run_id("baseline", 0)
    eid = make_episode_id(run_id, "selection", env_seed)
    episode = dict(
        episode_id=eid,
        run_id=run_id,
        arm="baseline",
        train_seed=0,
        env_seed=env_seed,
        seed_set="selection",
        success=max(coverage) > 0.95,
        max_coverage=max(coverage),
        t_max_coverage=int(np.argmax(coverage)),
        final_coverage=coverage[-1],
        episode_length=n,
        init_agent_pos=[100.0, 100.0],
        init_block_pose=list(block_poses[0]),
    )
    steps = [
        dict(
            episode_id=eid,
            t=t,
            agent_pos=[100.0, 100.0],
            block_pose=list(map(float, block_poses[t])),
            action=list(map(float, actions[t])),
            coverage=float(coverage[t]),
        )
        for t in range(n)
    ]
    return episode, steps


def tables(*episodes: tuple[dict, list[dict]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    return (
        pd.DataFrame([e for e, _ in episodes]),
        pd.DataFrame([s for _, steps in episodes for s in steps]),
    )
