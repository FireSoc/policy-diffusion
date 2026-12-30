"""Cluster failure frames in CLIP space (CLAUDE.md, targeting method step 3).

Input: the failure frames of one rollout set (default: the first baseline training seed's selection
rollouts), i.e. frames of failed episodes with t >= t_max_coverage, optionally thinned to every
`analysis.failure_frame_stride`-th step. Clustering runs on the L2-normalised CLIP embeddings, never on the
UMAP projection; UMAP is computed only so the clusters can be inspected in the FiftyOne App.

Outputs (plain files are the contract for Phase 5; FiftyOne is for humans):

    runs/<exp>/analysis/failure_clusters.parquet   episode_id, run_id, seed_set, t, frame_key, cluster_id
    runs/<exp>/analysis/failure_clusters.json      parameters and cluster sizes
    FiftyOne rollouts dataset: `cluster_id` field (None on non-clustered frames), brain key `clip_umap_failures`

Cluster ids are relabelled by size: 0 is the largest cluster. HDBSCAN noise keeps the label -1.

CLI:  uv run python -m dengine.analysis.cluster --config configs/base.yaml [exp.yaml] [--run-id baseline_s0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dengine.config import AnalysisConfig, ExperimentConfig, load_config
from dengine.data.schema import make_run_id

CLUSTER_FIELD = "cluster_id"
UMAP_BRAIN_KEY = "clip_umap_failures"
TABLE_COLUMNS = ["episode_id", "run_id", "seed_set", "t", "frame_key", "cluster_id"]


def clusters_path(exp_dir: str | Path) -> Path:
    return Path(exp_dir) / "analysis" / "failure_clusters.parquet"


def select_failure_frames(frames: pd.DataFrame, run_id: str, seed_set: str, stride: int = 1) -> pd.DataFrame:
    """Failure frames of one rollout set, keeping steps t_max_coverage, t_max_coverage + stride, ...

    `frames` is the table from `fo_ingest.rollout_frame_table`.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    keep = (
        (frames["run_id"] == run_id)
        & (frames["seed_set"] == seed_set)
        & frames["is_failure_frame"]
        & ((frames["t"] - frames["t_max_coverage"]) % stride == 0)
    )
    return frames[keep].sort_values(["episode_id", "t"], ignore_index=True)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Row-normalise (N, D) -> (N, D). On unit vectors, Euclidean k-means groups by cosine similarity,
    which is how CLIP embeddings are meant to be compared."""
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)


def relabel_by_size(labels: np.ndarray) -> np.ndarray:
    """Rename clusters so 0 is the largest (ties: smaller original label first). -1 (noise) is kept."""
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    order = sorted(zip(-counts, ids, strict=True))  # descending size, then ascending id
    mapping = {int(old): new for new, (_, old) in enumerate(order)}
    return np.array([mapping.get(int(lab), -1) for lab in labels], dtype=np.int64)


def cluster_embeddings(embeddings: np.ndarray, acfg: AnalysisConfig, seed: int) -> np.ndarray:
    """Cluster (N, D) embeddings -> (N,) int labels, relabelled by size. Deterministic in `seed`."""
    x = l2_normalize(np.asarray(embeddings, dtype=np.float64))
    if acfg.cluster_method == "kmeans":
        if len(x) < acfg.n_clusters:
            raise ValueError(f"{len(x)} failure frames is fewer than n_clusters={acfg.n_clusters}")
        from sklearn.cluster import KMeans

        labels = KMeans(n_clusters=acfg.n_clusters, n_init=10, random_state=seed).fit_predict(x)
    elif acfg.cluster_method == "hdbscan":
        from sklearn.cluster import HDBSCAN  # deterministic; no seed needed

        labels = HDBSCAN(min_cluster_size=acfg.hdbscan_min_cluster_size, copy=True).fit_predict(x)
    else:
        raise ValueError(f"cluster_method must be 'kmeans' or 'hdbscan', got {acfg.cluster_method!r}")
    return relabel_by_size(labels)


def cluster_failures(
    frames: pd.DataFrame,
    embeddings_cache: str | Path,
    acfg: AnalysisConfig,
    seed: int,
    run_id: str,
    seed_set: str,
) -> pd.DataFrame:
    """Select failure frames, look up their cached embeddings, cluster. Returns a TABLE_COLUMNS table."""
    from dengine.analysis.embed import load_embeddings

    failures = select_failure_frames(frames, run_id, seed_set, acfg.failure_frame_stride)
    if failures.empty:
        raise ValueError(f"no failure frames for run {run_id!r}, seed set {seed_set!r}")
    _, emb = load_embeddings(embeddings_cache, failures["frame_key"].tolist())  # (N, D)
    return failures.assign(cluster_id=cluster_embeddings(emb, acfg, seed))[TABLE_COLUMNS]


def save_clusters(table: pd.DataFrame, exp_dir: str | Path, params: dict) -> Path:
    path = clusters_path(exp_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    sizes = table.groupby("cluster_id").agg(frames=("frame_key", "size"), episodes=("episode_id", "nunique"))
    summary = {
        **params,
        "n_frames": len(table),
        "n_episodes": int(table["episode_id"].nunique()),
        "clusters": {str(c): {k: int(v) for k, v in row.items()} for c, row in sizes.iterrows()},
    }
    path.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    return path


def write_to_fiftyone(
    dataset, table: pd.DataFrame, embeddings_cache: str | Path, acfg: AnalysisConfig, seed: int
) -> None:
    """Set `cluster_id` on every sample (None if not clustered) and compute a seeded UMAP of the clustered ones.

    UMAP reads embeddings from the disk cache, not the dataset's field, so it works right after a re-ingest
    (which drops the field) without re-running `embed`.
    """
    import fiftyone.brain as fob
    from fiftyone import ViewField as F

    from dengine.analysis.embed import load_embeddings

    by_key = dict(zip(table["frame_key"], table["cluster_id"].astype(int), strict=True))
    dataset.set_values(CLUSTER_FIELD, [by_key.get(k) for k in dataset.values("frame_key")])

    view = dataset.match(F("frame_key").is_in(list(by_key)))
    if UMAP_BRAIN_KEY in dataset.list_brain_runs():
        dataset.delete_brain_run(UMAP_BRAIN_KEY)
    _, emb = load_embeddings(embeddings_cache, view.values("frame_key"))  # (n, D), in view order
    fob.compute_visualization(
        view,
        embeddings=emb,
        method="umap",
        brain_key=UMAP_BRAIN_KEY,
        seed=seed,
        num_neighbors=min(acfg.umap_neighbors, len(view) - 1),  # UMAP needs neighbours < samples
        progress=False,
    )
    dataset.save_view("failure_clusters", view.sort_by(CLUSTER_FIELD), overwrite=True)


def run(cfg: ExperimentConfig, run_id: str, seed_set: str = "selection") -> pd.DataFrame:
    """Cluster from disk, save the plain table, and update the FiftyOne rollouts dataset if it exists."""
    import fiftyone as fo

    from dengine.analysis import embed, fo_ingest

    frames = fo_ingest.rollout_frame_table(cfg.exp_dir)
    cache = embed.cache_path(cfg.exp_dir, cfg.analysis, "rollouts")
    table = cluster_failures(frames, cache, cfg.analysis, cfg.seed, run_id, seed_set)
    params = {
        "run_id": run_id,
        "seed_set": seed_set,
        "seed": cfg.seed,
        "model_tag": embed.model_tag(cfg.analysis),
        "method": cfg.analysis.cluster_method,
        "n_clusters": cfg.analysis.n_clusters,
        "hdbscan_min_cluster_size": cfg.analysis.hdbscan_min_cluster_size,
        "failure_frame_stride": cfg.analysis.failure_frame_stride,
    }
    save_clusters(table, cfg.exp_dir, params)

    name = fo_ingest.dataset_name(cfg.name, "rollouts")
    if fo.dataset_exists(name):
        write_to_fiftyone(fo.load_dataset(name), table, cache, cfg.analysis, cfg.seed)
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/base.yaml"])
    ap.add_argument("--run-id", help="rollout run to cluster (default: baseline, first training seed)")
    ap.add_argument("--seed-set", default="selection")
    args = ap.parse_args()
    cfg = load_config(*args.config)

    run_id = args.run_id or make_run_id("baseline", cfg.train.seeds[0])
    table = run(cfg, run_id, args.seed_set)
    sizes = table["cluster_id"].value_counts().sort_index().to_dict()
    print(f"{clusters_path(cfg.exp_dir)}: {len(table)} failure frames, clusters (id: frames) {sizes}")


if __name__ == "__main__":
    main()
