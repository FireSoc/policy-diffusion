"""`targeted_clip` arm: kNN vote in CLIP embedding space, by cosine similarity (see `knn_vote`)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from dengine.config import SelectConfig
from dengine.select.frames import FailureFrames, PoolFrames
from dengine.select.knn_vote import knn_vote_select
from dengine.select.selection import Selection

ARM = "targeted_clip"


def select(
    pool_lengths: Mapping[int, int],
    failures: FailureFrames,
    pool_frames: PoolFrames,
    budget: int,
    seed: int,
    cfg: SelectConfig,
) -> Selection:
    if pool_frames.embedding is None:
        raise ValueError("targeted_clip needs pool_frames.embedding")
    return knn_vote_select(
        arm=ARM,
        failures=failures,
        failure_features=_unit_rows(failures.embedding),
        pool_frames=pool_frames,
        pool_features=_unit_rows(pool_frames.embedding),
        pool_lengths=pool_lengths,
        budget=budget,
        seed=seed,
        k=cfg.k_neighbors,
        min_cluster_size=cfg.min_cluster_size,
        similarity=_dot,
        params={"space": "clip", "similarity": "cosine"},
    )


def _unit_rows(x: np.ndarray) -> np.ndarray:
    """(n, D) -> (n, D) with every row scaled to length 1, so a dot product is the cosine similarity."""
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)  # (n, 1), broadcasts across the D columns
    return x / np.maximum(norms, 1e-12)


def _dot(query: np.ndarray, pool: np.ndarray) -> np.ndarray:
    return query @ pool.T  # (n, D) @ (D, M) -> (n, M)
