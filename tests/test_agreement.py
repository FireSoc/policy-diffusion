import numpy as np
import pandas as pd
import pytest

from dengine.analysis.agreement import adjusted_rand_index, cluster_type_agreement, label_accuracy
from dengine.analysis.cluster import TABLE_COLUMNS


def _heuristic():
    return pd.DataFrame(
        {
            "primary": ["rotation_error", "stall", "push_away", "rotation_error"],
            "secondary": [(), ("translation_error",), ("stall",), ()],
        },
        index=pd.Index(["a", "b", "c", "d"], name="episode_id"),
    )


def test_label_accuracy_hand_computed():
    hand = {"a": "rotation_error", "b": "translation_error", "c": "push_away", "d": "stall"}
    acc = label_accuracy(_heuristic(), hand)
    assert acc.n == 4
    assert acc.accuracy == pytest.approx(2 / 4)  # a, c
    assert acc.accuracy_any == pytest.approx(3 / 4)  # a, c, and b via its secondary type
    assert acc.confusion.loc["translation_error", "stall"] == 1
    assert acc.confusion.loc["stall", "rotation_error"] == 1
    assert acc.confusion.to_numpy().sum() == 4


def test_label_accuracy_rejects_unlabelled_episodes():
    with pytest.raises(KeyError, match="zzz"):
        label_accuracy(_heuristic(), {"a": "stall", "zzz": "stall"})
    with pytest.raises(ValueError):
        label_accuracy(_heuristic(), {})


def test_ari_hand_computed():
    # Identical partitions (up to relabelling) -> 1.
    assert adjusted_rand_index(np.array([[3, 0], [0, 2]])) == pytest.approx(1.0)
    assert adjusted_rand_index(np.array([[0, 3], [2, 0]])) == pytest.approx(1.0)
    # Labels [0,0,1,1] vs [0,1,0,1]: index 0, expected (2*2)/6, max 2 -> (0 - 2/3) / (2 - 2/3) = -0.5.
    assert adjusted_rand_index(np.array([[1, 1], [1, 1]])) == pytest.approx(-0.5)
    assert adjusted_rand_index(np.array([[5]])) == pytest.approx(1.0)


def test_ari_matches_sklearn():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 4, 200), rng.integers(0, 3, 200)
    b[:100] = a[:100] % 3  # partial agreement
    table = pd.crosstab(a, b).to_numpy()
    assert adjusted_rand_index(table) == pytest.approx(sklearn_metrics.adjusted_rand_score(a, b))


def _frames():
    # Episode a: 3 frames in cluster 0. b: 2 frames in cluster 1, 1 in cluster 0. c: 1 frame each in 1 and 2.
    rows = [
        ("a", 0, 0),
        ("a", 2, 0),
        ("a", 4, 0),
        ("b", 0, 1),
        ("b", 2, 1),
        ("b", 4, 0),
        ("c", 0, 2),
        ("c", 2, 1),
    ]
    return pd.DataFrame(rows, columns=["episode_id", "t", "cluster_id"])


def test_cluster_agreement_frame_level():
    types = pd.Series({"a": "rotation_error", "b": "stall", "c": "stall"})
    out = cluster_type_agreement(_frames(), types)
    assert out.level == "frame" and out.n == 8
    assert out.contingency.loc[0, "rotation_error"] == 3
    assert out.contingency.loc[0, "stall"] == 1
    assert out.contingency.loc[1, "stall"] == 3
    assert out.contingency.loc[2, "stall"] == 1
    assert out.ari == pytest.approx(adjusted_rand_index(out.contingency.to_numpy()))


def test_cluster_agreement_episode_level_majority():
    types = pd.Series({"a": "rotation_error", "b": "stall", "c": "stall"})
    out = cluster_type_agreement(_frames(), types, level="episode")
    # Majorities: a -> 0, b -> 1, c -> tie between 1 and 2 -> 1 (smallest id). Perfect agreement.
    assert out.n == 3
    assert out.contingency.loc[1, "stall"] == 2
    assert out.ari == pytest.approx(1.0)


def test_cluster_agreement_rejects_untyped_episodes():
    with pytest.raises(KeyError):
        cluster_type_agreement(_frames(), pd.Series({"a": "stall"}))
    with pytest.raises(ValueError):
        cluster_type_agreement(_frames(), pd.Series({"a": "stall"}), level="run")
    with pytest.raises(ValueError, match="no clustered frames"):
        cluster_type_agreement(_frames().iloc[:0], pd.Series({"a": "stall"}))


def test_cluster_agreement_reads_phase3_cluster_table():
    # Exactly the columns cluster.py writes to failure_clusters.parquet.
    table = pd.DataFrame(
        [("a", "baseline_s0", "selection", t, f"frames/a/{t:04d}.png", 0) for t in range(3)]
        + [("b", "baseline_s0", "selection", t, f"frames/b/{t:04d}.png", 1) for t in range(2)],
        columns=TABLE_COLUMNS,
    )
    out = cluster_type_agreement(table, pd.Series({"a": "push_away", "b": "stall"}))
    assert out.n == 5 and out.ari == pytest.approx(1.0)
