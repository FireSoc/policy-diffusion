import json
import uuid
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from synthetic_rollouts import BLUE, EPISODES, RED, RUN_ID, MeanRGBEmbedder, make_experiment

from dengine.analysis.cluster import (
    TABLE_COLUMNS,
    cluster_embeddings,
    cluster_failures,
    clusters_path,
    relabel_by_size,
    save_clusters,
    select_failure_frames,
)
from dengine.analysis.embed import embed_frames
from dengine.analysis.fo_ingest import rollout_frame_table
from dengine.config import AnalysisConfig, config_from_dict
from dengine.data.schema import make_episode_id

KMEANS2 = AnalysisConfig(n_clusters=2)


@pytest.fixture
def embedded(tmp_path):
    make_experiment(tmp_path)
    frames = rollout_frame_table(tmp_path)
    cache = tmp_path / "rollouts.npz"
    embed_frames(frames, tmp_path, cache, MeanRGBEmbedder())
    return frames, cache


def test_select_failure_frames_filters_run_seed_set_and_stride(embedded):
    frames, _ = embedded
    sel = select_failure_frames(frames, RUN_ID, "selection")
    assert sel["is_failure_frame"].all() and set(sel["seed_set"]) == {"selection"}
    n_selection_failures = (frames["is_failure_frame"] & (frames["seed_set"] == "selection")).sum()
    assert len(sel) == n_selection_failures

    # Episode 200_001 peaks at t=2 and runs to t=7: stride 3 keeps t = 2, 5.
    thinned = select_failure_frames(frames, RUN_ID, "selection", stride=3)
    ep = thinned[thinned["episode_id"] == make_episode_id(RUN_ID, "selection", 200_001)]
    assert ep["t"].tolist() == [2, 5]
    assert select_failure_frames(frames, "other_s0", "selection").empty
    with pytest.raises(ValueError):
        select_failure_frames(frames, RUN_ID, "selection", stride=0)


def test_relabel_by_size():
    labels = np.array([5, 5, 2, 2, 2, -1, 9])
    assert relabel_by_size(labels).tolist() == [1, 1, 0, 0, 0, -1, 2]


def test_planted_clusters_are_recovered(embedded):
    frames, cache = embedded
    table = cluster_failures(frames, cache, KMEANS2, seed=0, run_id=RUN_ID, seed_set="selection")
    assert list(table.columns) == TABLE_COLUMNS
    colour = {make_episode_id(RUN_ID, ss, s): c for ss, s, _, c in EPISODES}
    per_episode = table.groupby("episode_id")["cluster_id"].agg(set)
    # Every episode's failure frames land in one cluster, and red and blue episodes in different ones.
    assert all(len(c) == 1 for c in per_episode)
    red = {next(iter(c)) for e, c in per_episode.items() if colour[e] == RED}
    blue = {next(iter(c)) for e, c in per_episode.items() if colour[e] == BLUE}
    assert len(red) == len(blue) == 1 and red != blue


def test_kmeans_is_deterministic_under_a_seed():
    x = np.random.default_rng(0).normal(size=(200, 16))
    a = cluster_embeddings(x, AnalysisConfig(n_clusters=5), seed=3)
    b = cluster_embeddings(x, AnalysisConfig(n_clusters=5), seed=3)
    assert a.tolist() == b.tolist()
    sizes = np.bincount(a)
    assert (np.diff(sizes) <= 0).all()  # cluster 0 is the largest


def test_kmeans_needs_enough_frames():
    with pytest.raises(ValueError, match="fewer than n_clusters"):
        cluster_embeddings(np.ones((3, 4)), AnalysisConfig(n_clusters=6), seed=0)


def test_hdbscan_and_unknown_method():
    rng = np.random.default_rng(0)
    centres = np.eye(8)[:2] * 10
    x = np.concatenate([c + rng.normal(scale=0.1, size=(30, 8)) for c in centres])
    labels = cluster_embeddings(x, AnalysisConfig(cluster_method="hdbscan", hdbscan_min_cluster_size=5), 0)
    assert set(labels[:30]) != set(labels[30:])
    with pytest.raises(ValueError, match="cluster_method"):
        cluster_embeddings(x, AnalysisConfig(cluster_method="dbscan"), 0)


def test_save_clusters_writes_table_and_summary(tmp_path):
    table = pd.DataFrame(
        {
            "episode_id": ["a", "a", "b"],
            "run_id": ["r"] * 3,
            "seed_set": ["selection"] * 3,
            "t": [3, 4, 1],
            "frame_key": ["frames/a/0003.png", "frames/a/0004.png", "frames/b/0001.png"],
            "cluster_id": [0, 0, 1],
        }
    )
    path = save_clusters(table, tmp_path, {"method": "kmeans"})
    assert path == clusters_path(tmp_path)
    pd.testing.assert_frame_equal(pd.read_parquet(path), table)
    summary = json.loads(path.with_suffix(".json").read_text())
    assert summary["clusters"] == {"0": {"frames": 2, "episodes": 1}, "1": {"frames": 1, "episodes": 1}}


@pytest.mark.slow
def test_end_to_end_with_fiftyone(tmp_path):
    """Synthetic rollouts -> ingest -> embed (stub) -> cluster -> FiftyOne fields and UMAP."""
    import fiftyone as fo

    from dengine.analysis import cluster, embed, fo_ingest

    cfg = config_from_dict({"name": f"pytest_{uuid.uuid4().hex[:8]}", "paths": {"runs_dir": str(tmp_path)}})
    cfg = replace(cfg, analysis=KMEANS2)
    name = fo_ingest.dataset_name(cfg.name, "rollouts")
    try:
        make_experiment(cfg.exp_dir)
        ds = fo_ingest.ingest_rollouts(cfg)
        embed.embed_kind(cfg, "rollouts", MeanRGBEmbedder())
        assert ds.count(embed.EMBEDDING_FIELD) == len(ds)
        table = cluster.run(cfg, RUN_ID)
        ds.reload()
        assert ds.count(cluster.CLUSTER_FIELD) == len(table)
        assert cluster.UMAP_BRAIN_KEY in ds.list_brain_runs()
        assert cluster.clusters_path(cfg.exp_dir).exists()
        cluster.run(cfg, RUN_ID)  # re-run replaces the brain run instead of failing on the existing key
    finally:
        if fo.dataset_exists(name):
            fo.delete_dataset(name)
