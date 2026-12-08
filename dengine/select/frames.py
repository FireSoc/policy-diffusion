"""Selector inputs: plain numpy arrays, one row per frame.

The selectors never touch FiftyOne, CLIP or the simulator. Phase 3 supplies embeddings and cluster ids,
Phase 4 supplies pool poses, and the orchestrator (Phase 6) packs them into these two types.

Row i of every array describes the same frame. States are `dengine.data.schema.state_vector` rows:
`[agent_x, agent_y, block_x, block_y, sin θ, cos θ]`, unnormalised (the state selector normalises).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# HDBSCAN labels frames it cannot place in any cluster as -1. Those frames get no budget of their own.
NOISE_CLUSTER = -1


# eq=False: numpy arrays don't support ==-based dataclass equality.
@dataclass(frozen=True, eq=False)
class FailureFrames:
    """Frames from failed selection rollouts (t_max_coverage onward), with their failure cluster.

    Both feature spaces are required so that both targeted arms vote with exactly the same frames and
    therefore get the same budget allocation.
    """

    episode_id: np.ndarray  # (N,) str: rollout episode ids (schema.make_episode_id)
    t: np.ndarray  # (N,) int: step index within the rollout
    cluster_id: np.ndarray  # (N,) int: failure cluster; NOISE_CLUSTER for unclustered frames
    embedding: np.ndarray  # (N, D) float: CLIP image embedding
    state: np.ndarray  # (N, 6) float: state_vector

    def __post_init__(self):
        n = _check_rows(self, ("episode_id", "t", "cluster_id", "embedding", "state"))
        if n == 0:
            raise ValueError("FailureFrames is empty: there are no failures to target")
        _check_width(self.state, 6, "state")


# eq=False: numpy arrays don't support ==-based dataclass equality.
@dataclass(frozen=True, eq=False)
class PoolFrames:
    """Frames from retrieval-pool demos. A feature may be None if the selector using it doesn't need it.

    If both features are given they must be row-aligned (same frames, same order).
    """

    episode_id: np.ndarray  # (M,) int: LeRobot episode index, as in split.json
    t: np.ndarray  # (M,) int: frame index within the demo
    embedding: np.ndarray | None = None  # (M, D) float: CLIP image embedding
    state: np.ndarray | None = None  # (M, 6) float: state_vector

    def __post_init__(self):
        fields = ("episode_id", "t") + tuple(
            f for f in ("embedding", "state") if getattr(self, f) is not None
        )
        _check_rows(self, fields)
        if self.state is not None:
            _check_width(self.state, 6, "state")


def _check_rows(obj, fields: tuple[str, ...]) -> int:
    """All arrays must have the same number of rows; returns it."""
    lengths = {f: len(getattr(obj, f)) for f in fields}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"{type(obj).__name__}: row counts differ: {lengths}")
    return next(iter(lengths.values()))


def _check_width(a: np.ndarray, width: int, name: str) -> None:
    if np.ndim(a) != 2 or np.shape(a)[1] != width:
        raise ValueError(f"{name} must have shape (n, {width}), got {np.shape(a)}")
