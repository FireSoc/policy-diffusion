"""A selector's output, its JSON log, and the cross-arm checks (frame budget, overlap).

Log file: `runs/<exp>/selections/<arm>.json`. Common fields for every arm:

    arm, seed, budget, episode_ids (in selection order), frames_added

Targeted arms add `allocation`, `clusters` (per-cluster scores and picks), `fallback` and `params`
(see `dengine/select/knn_vote.py`).
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Selection:
    arm: str
    episode_ids: tuple[int, ...]  # pool episode ids, in the order they were picked
    log: dict[str, Any] = field(default_factory=dict)  # everything written to the JSON log


def frames_added(episode_ids: Iterable[int], pool_lengths: Mapping[int, int]) -> int:
    """Total demo frames an arm adds: demos vary in length, so B demos is not a fixed amount of data."""
    return sum(int(pool_lengths[e]) for e in episode_ids)


def check_selection(episode_ids: Collection[int], pool_lengths: Mapping[int, int], budget: int) -> None:
    """Raise unless the selection is exactly `budget` distinct pool episodes (a selector bug otherwise)."""
    if len(episode_ids) != budget:
        raise RuntimeError(f"selected {len(episode_ids)} episodes, budget is {budget}")
    if len(set(episode_ids)) != len(episode_ids):
        raise RuntimeError("selection contains duplicate episodes")
    outside = set(episode_ids) - set(pool_lengths)
    if outside:
        raise RuntimeError(f"selection contains non-pool episodes {sorted(outside)}")


def selection_log_path(exp_dir: str | Path, arm: str) -> Path:
    return Path(exp_dir) / "selections" / f"{arm}.json"


def write_selection_log(selection: Selection, exp_dir: str | Path) -> Path:
    path = selection_log_path(exp_dir, selection.arm)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(selection.log, indent=1))
    return path


def read_selected_ids(exp_dir: str | Path, arm: str) -> tuple[int, ...]:
    log = json.loads(selection_log_path(exp_dir, arm).read_text())
    return tuple(log["episode_ids"])


def jaccard(a: Iterable[int], b: Iterable[int]) -> float:
    """|A ∩ B| / |A ∪ B|; 1.0 when both are empty."""
    a, b = set(a), set(b)
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def frame_imbalance(frames_by_arm: Mapping[str, int], tolerance: float) -> list[tuple[str, str, float]]:
    """Pairs of arms whose added frame counts differ by more than `tolerance`, relative to the smaller.

    Returns [(arm_a, arm_b, relative_difference), ...]; an empty list means the arms are comparable.
    """
    arms = sorted(frames_by_arm)
    flagged = []
    for i, a in enumerate(arms):
        for b in arms[i + 1 :]:
            lo, hi = sorted((frames_by_arm[a], frames_by_arm[b]))
            if lo == 0:
                diff = float("inf") if hi else 0.0
            else:
                diff = (hi - lo) / lo
            if diff > tolerance:
                flagged.append((a, b, diff))
    return flagged
