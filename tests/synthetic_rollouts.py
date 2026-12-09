"""Synthetic rollout outputs that follow `dengine.data.schema`, for testing the Phase 3 analysis.

Frames are tiny solid-colour PNGs. Failure frames of the "red" episodes are red and those of the "blue"
episodes are blue; every other frame is grey. With `mean_rgb_embedder` as the stub CLIP model, the
failure frames therefore form two planted clusters.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from dengine.data.schema import (
    EPISODE_SCHEMA,
    STEP_SCHEMA,
    frame_path,
    make_episode_id,
    make_run_id,
    rollout_dir,
    write_table,
)

RUN_ID = make_run_id("baseline", 0)
GREY, RED, BLUE = (128, 128, 128), (220, 30, 30), (30, 30, 220)

# (seed_set, env_seed, coverage per step, failure colour or None for a success)
EPISODES = [
    ("selection", 200_000, [0.1, 0.3, 0.6, 0.8, 0.97], None),
    ("selection", 200_001, [0.1, 0.4, 0.7, 0.6, 0.5, 0.5, 0.4, 0.4], RED),
    ("selection", 200_002, [0.2, 0.2, 0.3, 0.5, 0.6, 0.9, 0.85, 0.8], BLUE),
    ("selection", 200_003, [0.1, 0.5, 0.4, 0.4, 0.3, 0.3, 0.3, 0.2], RED),
    ("selection", 200_004, [0.1, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], BLUE),
    ("eval", 100_000, [0.2, 0.5, 0.4, 0.3], RED),
]
SAVE_EVERY = 2  # like the logger: every k-th frame, plus every frame from t_max_coverage on


def saved_ts(coverage: list[float]) -> list[int]:
    t_max = int(np.argmax(coverage))
    return sorted({t for t in range(len(coverage)) if t % SAVE_EVERY == 0 or t >= t_max})


def _write_png(path: Path, rgb: tuple[int, int, int], t: int) -> None:
    # A per-t brightness wiggle keeps every PNG's bytes distinct while preserving its colour cluster.
    image = np.empty((8, 8, 3), dtype=np.uint8)
    image[:] = np.clip(np.array(rgb) + (t % 5), 0, 255)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


def make_experiment(exp_dir: Path) -> pd.DataFrame:
    """Write episodes/steps parquet and frames under `exp_dir`. Returns the episodes table (all seed sets)."""
    all_episodes = []
    for seed_set in ("selection", "eval"):
        episodes, steps = [], []
        for ss, env_seed, cov, colour in EPISODES:
            if ss != seed_set:
                continue
            eid = make_episode_id(RUN_ID, seed_set, env_seed)
            t_max = int(np.argmax(cov))
            episodes.append(
                dict(
                    episode_id=eid,
                    run_id=RUN_ID,
                    arm="baseline",
                    train_seed=0,
                    env_seed=env_seed,
                    seed_set=seed_set,
                    success=max(cov) > 0.95,
                    max_coverage=max(cov),
                    t_max_coverage=t_max,
                    final_coverage=cov[-1],
                    episode_length=len(cov),
                    init_agent_pos=[100.0, 100.0],
                    init_block_pose=[200.0, 300.0, 0.5],
                )
            )
            for t, c in enumerate(cov):
                steps.append(
                    dict(
                        episode_id=eid,
                        t=t,
                        agent_pos=[100.0 + t, 100.0],
                        block_pose=[200.0, 300.0 + t, 0.5],
                        action=[101.0 + t, 100.0],
                        coverage=c,
                    )
                )
            for t in saved_ts(cov):
                failing = colour is not None and t >= t_max
                _write_png(frame_path(exp_dir, eid, t), colour if failing else GREY, t)
        d = rollout_dir(exp_dir, RUN_ID, seed_set)
        write_table(pd.DataFrame(episodes), EPISODE_SCHEMA, d / "episodes.parquet")
        write_table(pd.DataFrame(steps), STEP_SCHEMA, d / "steps.parquet")
        all_episodes += episodes
    return pd.DataFrame(all_episodes)


def make_pool_frames(exp_dir: Path, lengths: dict[int, int]) -> None:
    """Fake extracted pool frames: `lengths` maps pool episode id -> number of frames."""
    from dengine.analysis.fo_ingest import pool_frame_path

    for episode_id, n in lengths.items():
        for t in range(n):
            _write_png(pool_frame_path(exp_dir, episode_id, t), GREY, t + episode_id)


class MeanRGBEmbedder:
    """Stub `EmbedFn`: (B, H, W, 3) images -> (B, 3) mean colour. Counts how many images it saw."""

    def __init__(self):
        self.n_images = 0

    def __call__(self, images: list[np.ndarray]) -> np.ndarray:
        self.n_images += len(images)
        return np.stack([im.reshape(-1, 3).mean(axis=0) for im in images])
