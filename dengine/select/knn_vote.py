"""The frame-level kNN vote shared by `targeted_clip` and `targeted_state` (CLAUDE.md, Targeting v1).

The two arms differ only in the feature space and the similarity function; everything here is shared:

1. Each failure frame finds its k most similar pool frames. Each such neighbour is one "hit" for the
   pool episode it belongs to.
2. The budget is split across failure clusters (`allocation.allocate_budget`), identically for both arms.
3. Clusters pick in order of decreasing allocation (ties: smaller cluster id). Each takes its
   top-scoring episodes by hit count, skipping episodes an earlier cluster already took.
4. Fallback: if a cluster runs out of episodes with at least one hit, the leftover slots are filled
   after all clusters have picked, from the remaining pool ranked by hits from *all* failure frames
   (including noise and too-small clusters). Episodes with zero hits come last. So the total is always
   exactly the budget, and every fallback pick is logged.

Ties between episodes with the same hit count are broken by a seeded random permutation of the pool,
so they are deterministic under the seed and don't favour low episode ids.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from dengine.select.allocation import allocate_budget
from dengine.select.frames import FailureFrames, PoolFrames
from dengine.select.selection import Selection, check_selection, frames_added

# (n, D) query features, (M, D) pool features -> (n, M) similarities; higher means closer.
Similarity = Callable[[np.ndarray, np.ndarray], np.ndarray]

# Failure frames compared against the pool per block, so the (block, M) similarity matrix stays small
# (512 x 25k float64 is ~100 MB) however many failure frames there are.
_QUERY_BLOCK = 512


def knn_vote_select(
    *,
    arm: str,
    failures: FailureFrames,
    failure_features: np.ndarray,
    pool_frames: PoolFrames,
    pool_features: np.ndarray,
    pool_lengths: Mapping[int, int],
    budget: int,
    seed: int,
    k: int,
    min_cluster_size: int,
    similarity: Similarity,
    params: Mapping[str, Any],
) -> Selection:
    """Select `budget` pool episodes by kNN vote. `*_features` are the rows of `failures` / `pool_frames`
    in the arm's space; `params` describes that space and is copied into the log."""
    pool_ids = sorted(int(e) for e in pool_lengths)
    _check_inputs(pool_frames, pool_features, pool_ids, budget, k)
    if len(failure_features) != len(failures.cluster_id) or len(pool_features) != len(pool_frames.t):
        raise ValueError("feature rows must match the rows of failures / pool_frames")

    # Sort pool rows by (episode, t) so neighbour ties, broken by row order, don't depend on how the
    # caller ordered the frames. np.lexsort sorts by the last key first.
    order = np.lexsort((pool_frames.t, pool_frames.episode_id))
    pool_features = np.asarray(pool_features)[order]
    pool_episode = np.asarray(pool_frames.episode_id)[order].astype(int)  # (M,)

    neighbours = _nearest(np.asarray(failure_features), pool_features, k, similarity)  # (N, k) row ids
    hit_episodes = pool_episode[neighbours]  # (N, k): the pool episode of each neighbour

    clusters = np.asarray(failures.cluster_id).astype(int)  # (N,)
    cluster_sizes = dict(Counter(clusters.tolist()))  # {cluster_id: n failure frames}
    allocation = allocate_budget(cluster_sizes, budget, min_cluster_size)

    rng = np.random.default_rng(seed)
    tie_rank = {e: r for r, e in enumerate(rng.permutation(pool_ids).tolist())}

    def ranked(hits: Counter) -> list[int]:
        return sorted(hits, key=lambda e: (-hits[e], tie_rank[e]))

    chosen: list[int] = []
    cluster_logs = []
    for c in sorted(allocation, key=lambda c: (-allocation[c], c)):
        in_cluster = clusters == c
        hits = Counter(hit_episodes[in_cluster].ravel().tolist())
        taken = set(chosen)
        picks = [e for e in ranked(hits) if e not in taken][: allocation[c]]
        chosen += picks
        cluster_logs.append(
            {
                "cluster_id": c,
                "n_failure_frames": cluster_sizes[c],
                "n_failure_episodes": len(set(np.asarray(failures.episode_id)[in_cluster].tolist())),
                "allocation": allocation[c],
                "chosen": picks,
                "shortfall": allocation[c] - len(picks),
                "scores": {str(e): hits[e] for e in ranked(hits)},  # pool episode -> hits, best first
            }
        )

    all_hits = Counter(hit_episodes.ravel().tolist())
    taken = set(chosen)
    remaining = [e for e in pool_ids if e not in taken]
    by_all_hits = sorted(remaining, key=lambda e: (-all_hits[e], tie_rank[e]))
    fallback = by_all_hits[: budget - len(chosen)]
    chosen += fallback

    check_selection(chosen, pool_lengths, budget)
    log = {
        "arm": arm,
        "seed": seed,
        "budget": budget,
        "episode_ids": chosen,
        "frames_added": frames_added(chosen, pool_lengths),
        "allocation": {str(c): allocation[c] for c in sorted(allocation)},
        "clusters": cluster_logs,
        "fallback": [{"episode_id": e, "hits_all_failures": all_hits[e]} for e in fallback],
        "params": {"k_neighbors": k, "min_cluster_size": min_cluster_size, **params},
    }
    return Selection(arm, tuple(chosen), log)


def _check_inputs(
    pool_frames: PoolFrames, pool_features: np.ndarray | None, pool_ids: list[int], budget: int, k: int
) -> None:
    if pool_features is None:
        raise ValueError("pool_frames is missing the features this selector needs")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if budget > len(pool_ids):
        raise ValueError(f"budget {budget} exceeds the pool size {len(pool_ids)}")
    if len(pool_frames.episode_id) == 0:
        raise ValueError("pool_frames is empty")
    # Guards the core rule: only the retrieval pool may be selected, never the initial train set.
    outside = set(np.asarray(pool_frames.episode_id).astype(int).tolist()) - set(pool_ids)
    if outside:
        raise ValueError(f"pool_frames contains non-pool episodes, e.g. {sorted(outside)[:5]}")


def _nearest(query: np.ndarray, pool: np.ndarray, k: int, similarity: Similarity) -> np.ndarray:
    """(N, D), (M, D) -> (N, min(k, M)) indices of the most similar pool rows, best first.

    A stable sort breaks exact ties by pool row order, which the caller has made canonical.
    """
    k = min(k, len(pool))
    blocks = []
    for start in range(0, len(query), _QUERY_BLOCK):
        # numpy 2.x on macOS Accelerate emits spurious overflow/divide warnings from matmul even on
        # small, finite inputs. Silence them and check the result explicitly instead.
        with np.errstate(all="ignore"):
            sim = similarity(query[start : start + _QUERY_BLOCK], pool)  # (block, M)
        if not np.isfinite(sim).all():
            raise ValueError("non-finite similarities: do the features contain NaN or inf?")
        blocks.append(np.argsort(-sim, axis=1, kind="stable")[:, :k])
    return np.concatenate(blocks)
