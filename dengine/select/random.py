"""`random` arm: B pool demos drawn uniformly without replacement. The control for the targeted arms."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from dengine.config import SelectConfig
from dengine.select.frames import FailureFrames, PoolFrames
from dengine.select.selection import Selection, check_selection, frames_added

ARM = "random"


def select(
    pool_lengths: Mapping[int, int],
    failures: FailureFrames | None,
    pool_frames: PoolFrames | None,
    budget: int,
    seed: int,
    cfg: SelectConfig,
) -> Selection:
    """`failures`, `pool_frames` and `cfg` are unused; they keep the signature identical to the targeted arms."""
    pool_ids = sorted(int(e) for e in pool_lengths)  # sorted, so the draw doesn't depend on dict order
    if budget > len(pool_ids):
        raise ValueError(f"budget {budget} exceeds the pool size {len(pool_ids)}")
    chosen = np.random.default_rng(seed).choice(pool_ids, size=budget, replace=False).tolist()
    check_selection(chosen, pool_lengths, budget)
    log = {
        "arm": ARM,
        "seed": seed,
        "budget": budget,
        "episode_ids": chosen,
        "frames_added": frames_added(chosen, pool_lengths),
    }
    return Selection(ARM, tuple(chosen), log)
