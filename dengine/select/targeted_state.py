"""`targeted_state` arm: kNN vote in privileged sim-state space (see `knn_vote`).

State rows are `[agent_x, agent_y, block_x, block_y, sin θ, cos θ]`. Positions are in pixels (0..512)
while sin/cos lie in [-1, 1], so raw Euclidean distance would ignore the angle. Each dimension is
z-scored with the mean and std of the *pool* frames, then compared by Euclidean distance. The pool is
the fixed reference set being searched; the failure frames are a skewed sample and would give
statistics that change with every baseline.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from dengine.config import SelectConfig
from dengine.select.frames import FailureFrames, PoolFrames
from dengine.select.knn_vote import knn_vote_select
from dengine.select.selection import Selection

ARM = "targeted_state"


def select(
    pool_lengths: Mapping[int, int],
    failures: FailureFrames,
    pool_frames: PoolFrames,
    budget: int,
    seed: int,
    cfg: SelectConfig,
) -> Selection:
    if pool_frames.state is None:
        raise ValueError("targeted_state needs pool_frames.state")
    pool_state = np.asarray(pool_frames.state, dtype=np.float64)  # (M, 6)
    mean = pool_state.mean(axis=0)  # (6,)
    std = pool_state.std(axis=0)  # (6,)
    std = np.where(std > 1e-12, std, 1.0)  # a constant dimension carries no distance information
    return knn_vote_select(
        arm=ARM,
        failures=failures,
        failure_features=(np.asarray(failures.state, dtype=np.float64) - mean) / std,  # (N, 6)
        pool_frames=pool_frames,
        pool_features=(pool_state - mean) / std,  # (M, 6)
        pool_lengths=pool_lengths,
        budget=budget,
        seed=seed,
        k=cfg.k_neighbors,
        min_cluster_size=cfg.min_cluster_size,
        similarity=_neg_sq_euclidean,
        params={
            "space": "state",
            "similarity": "-euclidean on pool z-scored dims",
            "norm_mean": mean.tolist(),
            "norm_std": std.tolist(),
        },
    )


def _neg_sq_euclidean(query: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """(n, 6), (M, 6) -> (n, M) negative squared distances (same ranking as distance, no sqrt).

    Uses |q - p|^2 = |q|^2 - 2 q.p + |p|^2 to avoid building an (n, M, 6) difference array.
    """
    q_sq = (query**2).sum(axis=1)[:, None]  # (n, 1)
    p_sq = (pool**2).sum(axis=1)[None, :]  # (1, M)
    return -(q_sq - 2 * query @ pool.T + p_sq)
