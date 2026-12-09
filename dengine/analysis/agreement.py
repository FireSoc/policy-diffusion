"""How well heuristic failure types match hand labels and CLIP clusters (Phase 4).

Pure functions on plain mappings and DataFrames, so they are testable without FiftyOne. The FiftyOne glue
is thin: hand labels are tags on rollout samples, so `{sample.episode_id: tag}` read from the rollouts
dataset (one tag per labelled episode) is the `hand_labels` argument of `label_accuracy`; cluster ids are
a per-frame field written by `analysis/cluster.py`, and its `failure_clusters.parquet` table (columns
`episode_id, t, cluster_id`, ...) is the `frame_clusters` argument of `cluster_type_agreement`.

Reconciling per-frame clusters with per-episode types: by default every failure frame inherits its
episode's primary type and agreement is computed over frames. That matches how the clusters are used: the
targeted selectors allocate budget by the number of failure frames per cluster, so an episode should
weigh in proportion to its frames. `level="episode"` instead gives each episode its majority cluster (ties
to the smallest cluster id), a robustness check where every episode counts once. Clusters are taken as
given: HDBSCAN noise (-1) is one more cluster unless the caller filters it out first.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from dengine.analysis.cluster import CLUSTER_FIELD


@dataclass(frozen=True)
class LabelAccuracy:
    n: int  # hand-labelled episodes compared
    accuracy: float  # heuristic primary type == hand label
    accuracy_any: float  # hand label is the primary or one of the secondary types
    confusion: pd.DataFrame  # rows: hand label, columns: heuristic primary type, values: counts


def label_accuracy(heuristic: pd.DataFrame, hand_labels: Mapping[str, str]) -> LabelAccuracy:
    """Compare `heuristics.classify_failures` output with `{episode_id: hand_label}`.

    Raises KeyError if a hand-labelled episode has no heuristic label (e.g. it was a success), since
    silently dropping it would inflate accuracy.
    """
    if not hand_labels:
        raise ValueError("no hand labels")
    ids = list(hand_labels)
    missing = [i for i in ids if i not in heuristic.index]
    if missing:
        raise KeyError(f"hand-labelled episodes without a heuristic label: {missing}")
    hand = pd.Series([hand_labels[i] for i in ids], index=ids, name="hand")
    rows = heuristic.loc[ids]
    primary = rows["primary"].rename("heuristic")
    any_match = [h == p or h in s for h, p, s in zip(hand, rows["primary"], rows["secondary"], strict=True)]
    return LabelAccuracy(
        n=len(ids),
        accuracy=float((hand == primary).mean()),
        accuracy_any=float(np.mean(any_match)),
        confusion=pd.crosstab(hand, primary),
    )


def adjusted_rand_index(table: np.ndarray) -> float:
    """Adjusted Rand index (Hubert & Arabie 1985) from a contingency table of counts.

    Computed here rather than with scikit-learn so the core package does not depend on the curation extra.
    Returns 1.0 when both partitions are trivially identical (e.g. a single cluster and a single type).
    """
    table = np.asarray(table, dtype=np.float64)

    def pairs(x):
        return (x * (x - 1) / 2).sum()

    n = table.sum()
    index = pairs(table)
    a, b = pairs(table.sum(axis=1)), pairs(table.sum(axis=0))
    total = n * (n - 1) / 2
    expected = a * b / total if total else 0.0
    max_index = (a + b) / 2
    if max_index == expected:
        return 1.0
    return float((index - expected) / (max_index - expected))


@dataclass(frozen=True)
class ClusterAgreement:
    level: str  # "frame" or "episode"
    n: int  # frames or episodes compared
    ari: float
    contingency: pd.DataFrame  # rows: cluster id, columns: heuristic primary type, values: counts


def cluster_type_agreement(
    frame_clusters: pd.DataFrame, episode_types: pd.Series, level: str = "frame"
) -> ClusterAgreement:
    """Contingency table and ARI between CLIP clusters (per frame) and heuristic types (per episode).

    frame_clusters: columns `episode_id`, `t`, `cluster_id` (`CLUSTER_FIELD`), one row per failure frame,
    e.g. Phase 3's `failure_clusters.parquet`.
    episode_types: primary type indexed by episode_id (e.g. `classify_failures(...)["primary"]`).
    Raises KeyError if a clustered frame's episode has no type, ValueError if there are no frames.
    """
    if level not in ("frame", "episode"):
        raise ValueError(f"level must be 'frame' or 'episode', got {level!r}")
    if frame_clusters.empty:
        raise ValueError("no clustered frames to compare")  # ARI of nothing would read as perfect agreement
    missing = set(frame_clusters["episode_id"]) - set(episode_types.index)
    if missing:
        raise KeyError(f"clustered episodes without a heuristic type: {sorted(missing)}")
    if level == "frame":
        clusters = frame_clusters[CLUSTER_FIELD].to_numpy()
        types = episode_types.loc[frame_clusters["episode_id"]].to_numpy()
    else:
        majority = frame_clusters.groupby("episode_id")[CLUSTER_FIELD].agg(
            lambda c: c.value_counts().sort_index().idxmax()
        )
        clusters = majority.to_numpy()
        types = episode_types.loc[majority.index].to_numpy()
    table = pd.crosstab(pd.Series(clusters, name="cluster"), pd.Series(types, name="type"))
    return ClusterAgreement(
        level=level, n=len(clusters), ari=adjusted_rand_index(table.to_numpy()), contingency=table
    )
