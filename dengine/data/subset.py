"""Materialise a LeRobot dataset containing only chosen episodes (decisions.md D2).

Uses LeRobot's `dataset_tools.delete_episodes`, which writes a local dataset whose normalisation stats
are aggregated from the kept episodes only (so the retrieval pool never leaks into an arm's stats).
Episodes are renumbered 0..n-1 in original order; the original IDs are saved in `source_episodes.json`.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

MANIFEST = "source_episodes.json"


@dataclass(frozen=True)
class SubsetInfo:
    root: Path
    repo_id: str
    source_repo_id: str
    episodes: tuple[int, ...]  # original episode IDs, sorted
    n_frames: int


def read_manifest(root: str | Path) -> dict | None:
    p = Path(root) / MANIFEST
    return json.loads(p.read_text()) if p.exists() else None


def build_subset(
    source_repo_id: str, episodes: list[int] | tuple[int, ...], root: str | Path, repo_id: str
) -> SubsetInfo:
    """Build (or reuse) a local dataset at `root` with exactly `episodes` from `source_repo_id`."""
    from lerobot.datasets.dataset_tools import delete_episodes
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(root)
    keep = sorted({int(e) for e in episodes})
    if len(keep) != len(episodes):
        raise ValueError("duplicate episode IDs")

    m = read_manifest(root)
    if m is not None and m["source"] == source_repo_id and m["episodes"] == keep and m["repo_id"] == repo_id:
        return SubsetInfo(root, repo_id, source_repo_id, tuple(keep), m["n_frames"])  # up to date

    if root.exists():
        shutil.rmtree(root)  # stale or partial build of *this* subset dir; it is fully derived data
    src = LeRobotDataset(source_repo_id)
    bad = [e for e in keep if not 0 <= e < src.meta.total_episodes]
    if bad:
        raise ValueError(f"episode IDs out of range: {bad}")
    drop = [i for i in range(src.meta.total_episodes) if i not in set(keep)]
    sub = delete_episodes(src, drop, output_dir=root, repo_id=repo_id)

    expected = int(sum(src.meta.episodes["length"][i] for i in keep))
    if sub.meta.total_episodes != len(keep) or sub.meta.total_frames != expected:
        raise RuntimeError(
            f"subset mismatch: {sub.meta.total_episodes} eps / {sub.meta.total_frames} frames, "
            f"expected {len(keep)} / {expected}"
        )
    manifest = {"source": source_repo_id, "repo_id": repo_id, "episodes": keep, "n_frames": expected}
    (root / MANIFEST).write_text(json.dumps(manifest))
    return SubsetInfo(root, repo_id, source_repo_id, tuple(keep), expected)
