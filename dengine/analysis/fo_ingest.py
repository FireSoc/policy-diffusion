"""Rollout frames and retrieval-pool frames -> FiftyOne datasets.

Two datasets per experiment, both persistent so the App can open them later:

    dengine__<exp>__rollouts   one sample per saved rollout frame (all runs and seed sets found on disk)
    dengine__<exp>__pool       one sample per frame of every retrieval-pool demo

Re-ingest policy: **overwrite**. Each ingest deletes and rebuilds its dataset from the files on disk, so
the FiftyOne copy can never drift from the parquet/PNG sources. Embeddings and cluster ids are not lost:
they live in on-disk caches (`embed.py`, `cluster.py`) and are re-attached by re-running those steps.

The frame tables (`rollout_frame_table`, `pool_frame_table`) are plain pandas and need no FiftyOne, so
the clustering and selection code can use them directly.

Pool frame layout (decisions.md, "Pool frames as PNGs"):

    runs/<exp>/pool_frames/<episode_id:03d>/<t:04d>.png

`episode_id` is the original `lerobot/pusht` episode index and `t` its `frame_index`.

Every frame has a stable `frame_key`: its path relative to the experiment dir, e.g.
`frames/baseline_s0__selection__200003/0042.png` or `pool_frames/017/0005.png`. Embedding caches and
cluster tables are keyed by it, never by FiftyOne sample ids (which change on every re-ingest).

CLI:  uv run python -m dengine.analysis.fo_ingest --config configs/base.yaml [exp.yaml] [--only pool|rollouts]
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from dengine.config import ExperimentConfig, load_config
from dengine.data.schema import read_episodes, read_steps, validate_consistency

POOL_FRAMES_DIR = "pool_frames"
EPISODE_FIELDS = (
    "episode_id",
    "run_id",
    "arm",
    "train_seed",
    "env_seed",
    "seed_set",
    "success",
    "max_coverage",
    "t_max_coverage",
    "final_coverage",
    "episode_length",
    "init_agent_pos",
    "init_block_pose",
)
STEP_FIELDS = ("agent_pos", "block_pose", "action", "coverage")


# ---- names and paths -------------------------------------------------------------------------------


def dataset_name(exp_name: str, kind: str) -> str:
    """FiftyOne dataset name; namespaced because the FiftyOne DB is shared by every experiment."""
    if kind not in ("rollouts", "pool"):
        raise ValueError(f"kind must be 'rollouts' or 'pool', got {kind!r}")
    return f"dengine__{exp_name}__{kind}"


def pool_frame_path(exp_dir: str | Path, episode_id: int, t: int) -> Path:
    return Path(exp_dir) / POOL_FRAMES_DIR / f"{episode_id:03d}" / f"{t:04d}.png"


def frame_key(exp_dir: str | Path, path: str | Path) -> str:
    """Stable id of a frame: its path relative to the experiment dir, POSIX-style."""
    return Path(path).resolve().relative_to(Path(exp_dir).resolve()).as_posix()


def _frame_ts(episode_dir: Path) -> list[int]:
    """Frame indices present in an episode's frame dir (files are named `<t:04d>.png`)."""
    return sorted(int(p.stem) for p in episode_dir.glob("*.png"))


# ---- rollouts ----------------------------------------------------------------------------------------


def find_rollout_dirs(exp_dir: str | Path) -> list[Path]:
    """All `rollouts/<run_id>/<seed_set>/` dirs that contain an episodes table, sorted."""
    return sorted(p.parent for p in (Path(exp_dir) / "rollouts").glob("*/*/episodes.parquet"))


def is_failure_frame(success: pd.Series, t: pd.Series, t_max_coverage: pd.Series) -> pd.Series:
    """A failure frame is any frame of a failed episode at or after its peak coverage.

    These are the states where the policy got stuck or regressed (CLAUDE.md, targeting method step 2).
    """
    return ~success.astype(bool) & (t >= t_max_coverage)


def rollout_frame_table(exp_dir: str | Path, rollout_dirs: list[Path] | None = None) -> pd.DataFrame:
    """One row per saved rollout frame, with its episode metadata and the step record at that `t`.

    Columns: frame_key, filepath, t, is_failure_frame, every EPISODE_SCHEMA column, and the step columns
    agent_pos, block_pose, action, coverage. Sorted by (episode_id, t). Raises if a saved frame has no
    matching step row, or if an episode has no frames at all.
    """
    exp_dir = Path(exp_dir)
    dirs = find_rollout_dirs(exp_dir) if rollout_dirs is None else rollout_dirs
    tables = []
    for d in dirs:
        episodes, steps = read_episodes(d / "episodes.parquet"), read_steps(d / "steps.parquet")
        validate_consistency(episodes, steps)
        tables.append(_frames_for_rollout_dir(exp_dir, episodes, steps))
    if not tables:
        raise FileNotFoundError(f"no rollouts found under {exp_dir / 'rollouts'}")
    frames = pd.concat(tables, ignore_index=True)
    if frames["frame_key"].duplicated().any():
        raise ValueError("the same episode_id appears in more than one rollout dir")
    return frames.sort_values(["episode_id", "t"], ignore_index=True)


def _frames_for_rollout_dir(exp_dir: Path, episodes: pd.DataFrame, steps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for episode_id in episodes["episode_id"]:
        ts = _frame_ts(exp_dir / "frames" / episode_id)
        if not ts:
            raise FileNotFoundError(f"no saved frames for episode {episode_id!r}")
        rows += [(episode_id, t) for t in ts]
    frames = pd.DataFrame(rows, columns=["episode_id", "t"])

    step_cols = steps[["episode_id", "t", *STEP_FIELDS]]
    frames = frames.merge(step_cols, on=["episode_id", "t"], how="left", validate="one_to_one")
    if frames["coverage"].isna().any():
        bad = frames.loc[frames["coverage"].isna(), ["episode_id", "t"]].head(3).values.tolist()
        raise ValueError(f"saved frames without a step row, e.g. {bad}")
    frames = frames.merge(episodes[list(EPISODE_FIELDS)], on="episode_id", validate="many_to_one")

    paths = [
        exp_dir / "frames" / e / f"{t:04d}.png"
        for e, t in zip(frames["episode_id"], frames["t"], strict=True)
    ]
    frames["filepath"] = [str(p.resolve()) for p in paths]
    frames["frame_key"] = [frame_key(exp_dir, p) for p in paths]
    frames["is_failure_frame"] = is_failure_frame(frames["success"], frames["t"], frames["t_max_coverage"])
    return frames


# ---- retrieval pool ----------------------------------------------------------------------------------


def extract_pool_frames(exp_dir: str | Path, repo_id: str, pool_ids: tuple[int, ...]) -> int:
    """Write every frame of every pool episode as a PNG (layout in the module docstring).

    Skip policy: an episode whose dir already holds exactly its `length` frames is skipped, since the
    source dataset is immutable. Each episode is written to a temp dir and renamed into place, so an
    interrupted run never leaves a half-written episode that would later be skipped. Returns the number of
    frames written in this call.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    exp_dir = Path(exp_dir)
    lengths = LeRobotDatasetMetadata(repo_id).episodes["length"]
    todo = [e for e in pool_ids if len(_frame_ts(pool_frame_path(exp_dir, e, 0).parent)) != lengths[e]]
    if not todo:
        return 0
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id, episodes=list(todo))
    written = 0
    start = 0  # with an `episodes` filter, ds indices run over the kept episodes in order, back to back
    for episode_id in sorted(todo):
        n = int(lengths[episode_id])
        written += _write_pool_episode(
            ds, start, n, episode_id, pool_frame_path(exp_dir, episode_id, 0).parent
        )
        start += n
    if start != len(ds):
        raise RuntimeError(
            f"frame count mismatch: expected {start} frames for {len(todo)} episodes, got {len(ds)}"
        )
    return written


def _write_pool_episode(ds, start: int, n: int, episode_id: int, out_dir: Path) -> int:
    from PIL import Image

    tmp = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for i in range(start, start + n):
        item = ds[i]
        if int(item["episode_index"]) != episode_id:
            raise RuntimeError(f"index {i}: expected episode {episode_id}, got {int(item['episode_index'])}")
        # (3, 96, 96) float in [0, 1] (CHW, as LeRobot returns it) -> (96, 96, 3) uint8 (HWC, as PNG wants).
        # The video stores uint8, so round(x * 255) recovers the decoded pixels exactly.
        image = (item["observation.image"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        Image.fromarray(image).save(tmp / f"{int(item['frame_index']):04d}.png")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(tmp, out_dir)
    return n


def pool_frame_table(exp_dir: str | Path, pool_ids: tuple[int, ...]) -> pd.DataFrame:
    """One row per extracted pool frame: frame_key, filepath, episode_id, t. Sorted by (episode_id, t)."""
    exp_dir = Path(exp_dir)
    rows = []
    for episode_id in sorted(pool_ids):
        ts = _frame_ts(pool_frame_path(exp_dir, episode_id, 0).parent)
        if not ts:
            raise FileNotFoundError(f"pool episode {episode_id} has no extracted frames; run extraction")
        for t in ts:
            p = pool_frame_path(exp_dir, episode_id, t)
            rows.append((frame_key(exp_dir, p), str(p.resolve()), episode_id, t))
    return pd.DataFrame(rows, columns=["frame_key", "filepath", "episode_id", "t"])


# ---- FiftyOne ----------------------------------------------------------------------------------------


def _to_python(value):
    """FiftyOne stores BSON: convert numpy scalars/arrays to plain Python types."""
    if isinstance(value, np.ndarray):
        return [_to_python(v) for v in value.tolist()]
    if isinstance(value, list):
        return [_to_python(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def build_dataset(name: str, frames: pd.DataFrame):
    """(Re)create persistent FiftyOne dataset `name` with one sample per row of `frames` (overwrites)."""
    import fiftyone as fo

    dataset = fo.Dataset(name, overwrite=True, persistent=True)
    fields = [c for c in frames.columns if c != "filepath"]
    samples = [
        fo.Sample(filepath=row["filepath"], **{f: _to_python(row[f]) for f in fields})
        for row in frames.to_dict("records")
    ]
    dataset.add_samples(samples, progress=False)
    return dataset


def ingest_rollouts(cfg: ExperimentConfig, frames: pd.DataFrame | None = None):
    """Build the rollouts dataset, plus a saved view `by_episode` that groups frames by episode in t order."""
    frames = rollout_frame_table(cfg.exp_dir) if frames is None else frames
    dataset = build_dataset(dataset_name(cfg.name, "rollouts"), frames)
    dataset.save_view("by_episode", dataset.group_by("episode_id", order_by="t"))
    dataset.save_view("failure_frames", dataset.match({"is_failure_frame": True}))
    return dataset


def ingest_pool(cfg: ExperimentConfig, pool_ids: tuple[int, ...]):
    """Extract pool frames if needed, then build the pool dataset (grouped-by-episode view included)."""
    extract_pool_frames(cfg.exp_dir, cfg.data.repo_id, pool_ids)
    dataset = build_dataset(dataset_name(cfg.name, "pool"), pool_frame_table(cfg.exp_dir, pool_ids))
    dataset.save_view("by_episode", dataset.group_by("episode_id", order_by="t"))
    return dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/base.yaml"])
    ap.add_argument("--only", choices=["pool", "rollouts"], help="ingest just one dataset")
    args = ap.parse_args()
    cfg = load_config(*args.config)

    if args.only != "pool":
        ds = ingest_rollouts(cfg)
        n_fail = len(ds.match({"is_failure_frame": True}))
        print(
            f"{ds.name}: {len(ds)} frames, {len(ds.distinct('episode_id'))} episodes, {n_fail} failure frames"
        )
    if args.only != "rollouts":
        from dengine.splits import load_split

        ds = ingest_pool(cfg, load_split(cfg.exp_dir / "split.json").pool)
        print(f"{ds.name}: {len(ds)} frames, {len(ds.distinct('episode_id'))} episodes")


if __name__ == "__main__":
    main()
