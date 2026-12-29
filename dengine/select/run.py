"""CLI and glue for running all three Phase 5 selectors from on-disk analysis artifacts.

Reads:
  - runs/<exp>/split.json
  - runs/<exp>/analysis/failure_clusters.parquet
  - runs/<exp>/rollouts/<run_id>/<seed_set>/steps.parquet
  - runs/<exp>/embeddings/<model_tag>/{rollouts,pool}.npz
  - demo states from lerobot/pusht_keypoints (cached under runs/<exp>/analysis/)

Writes:
  - runs/<exp>/selections/{random,targeted_clip,targeted_state}.json
  - runs/<exp>/selections/summary.json
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from dengine.analysis.cluster import clusters_path
from dengine.analysis.embed import cache_path, load_embeddings
from dengine.analysis.fo_ingest import pool_frame_table
from dengine.config import ExperimentConfig, load_config
from dengine.data.demo_state import demo_state_arrays, load_demo_states
from dengine.data.schema import make_run_id, read_steps, rollout_dir, state_vector
from dengine.select import random as random_sel
from dengine.select import targeted_clip, targeted_state
from dengine.select.frames import FailureFrames, PoolFrames
from dengine.select.selection import (
    Selection,
    frame_imbalance,
    jaccard,
    write_selection_log,
)
from dengine.splits import load_split


def build_failure_frames(cfg: ExperimentConfig, run_id: str, seed_set: str = "selection") -> FailureFrames:
    """Assemble FailureFrames from failure_clusters.parquet, steps.parquet, and rollout CLIP embeddings."""
    cpath = clusters_path(cfg.exp_dir)
    clusters = pd.read_parquet(cpath)
    clusters = clusters[(clusters["run_id"] == run_id) & (clusters["seed_set"] == seed_set)].reset_index(
        drop=True
    )
    if len(clusters) == 0:
        raise ValueError(f"No failure clusters found for run_id={run_id!r}, seed_set={seed_set!r} in {cpath}")

    rdir = rollout_dir(cfg.exp_dir, run_id, seed_set)
    steps = read_steps(rdir / "steps.parquet")
    merged = clusters.merge(
        steps[["episode_id", "t", "agent_pos", "block_pose"]],
        on=["episode_id", "t"],
        how="left",
        validate="many_to_one",
    )
    if merged["agent_pos"].isna().any():
        raise RuntimeError("Some clustered failure frames are missing from steps.parquet")

    _, embs = load_embeddings(
        cache_path(cfg.exp_dir, cfg.analysis, "rollouts"),
        keys=merged["frame_key"].tolist(),
    )
    agent = np.stack(merged["agent_pos"].to_numpy())
    block = np.stack(merged["block_pose"].to_numpy())
    states = state_vector(agent, block)

    return FailureFrames(
        episode_id=merged["episode_id"].to_numpy(dtype=str),
        t=merged["t"].to_numpy(dtype=np.int64),
        cluster_id=merged["cluster_id"].to_numpy(dtype=np.int64),
        embedding=np.asarray(embs, dtype=np.float32),
        state=states,
    )


def build_pool_frames(cfg: ExperimentConfig, pool_ids: tuple[int, ...]) -> tuple[PoolFrames, dict[int, int]]:
    """Assemble PoolFrames (CLIP embeddings + sim states) and pool_lengths for retrieval pool episodes."""
    ptable = pool_frame_table(cfg.exp_dir, pool_ids)
    demo_df = load_demo_states(
        pool_ids,
        repo_id=cfg.data.keypoints_repo_id,
        cache_dir=cfg.exp_dir / "analysis",
    )
    merged = ptable.merge(
        demo_df[["episode_index", "t", "agent_pos", "block_pose"]],
        left_on=["episode_id", "t"],
        right_on=["episode_index", "t"],
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(ptable):
        raise RuntimeError(
            f"Pool frame/state alignment mismatch: {len(merged)} merged vs {len(ptable)} pool PNG frames"
        )
    merged = merged.sort_values(["episode_id", "t"], ignore_index=True)

    _, embs = load_embeddings(
        cache_path(cfg.exp_dir, cfg.analysis, "pool"),
        keys=merged["frame_key"].tolist(),
    )
    agent, block = demo_state_arrays(merged)
    states = state_vector(agent, block)

    pool_lengths = {int(ep): int(cnt) for ep, cnt in merged.groupby("episode_id").size().items()}
    pool_frames = PoolFrames(
        episode_id=merged["episode_id"].to_numpy(dtype=np.int64),
        t=merged["t"].to_numpy(dtype=np.int64),
        embedding=np.asarray(embs, dtype=np.float32),
        state=states,
    )
    return pool_frames, pool_lengths


def run_selections(
    cfg: ExperimentConfig, run_id: str | None = None, seed_set: str = "selection"
) -> dict[str, Selection]:
    """Run random, targeted_clip, and targeted_state selectors and write selection logs + summary."""
    split = load_split(cfg.exp_dir / "split.json")
    run_id = run_id or make_run_id("baseline", cfg.train.seeds[0])

    failures = build_failure_frames(cfg, run_id, seed_set)
    pool_frames, pool_lengths = build_pool_frames(cfg, split.pool)

    selections: dict[str, Selection] = {}
    for mod in (random_sel, targeted_clip, targeted_state):
        sel = mod.select(
            pool_lengths=pool_lengths,
            failures=failures,
            pool_frames=pool_frames,
            budget=cfg.data.budget,
            seed=cfg.seed,
            cfg=cfg.select,
        )
        write_selection_log(sel, cfg.exp_dir)
        selections[sel.arm] = sel
        print(f"[select] {sel.arm}: {len(sel.episode_ids)} episodes, " f"{sel.log['frames_added']} frames")

    frames_by_arm = {arm: int(sel.log["frames_added"]) for arm, sel in selections.items()}
    imbalanced = frame_imbalance(frames_by_arm, cfg.select.frame_tolerance)
    overlaps = {
        "targeted_clip__targeted_state": round(
            jaccard(selections["targeted_clip"].episode_ids, selections["targeted_state"].episode_ids), 4
        ),
        "targeted_clip__random": round(
            jaccard(selections["targeted_clip"].episode_ids, selections["random"].episode_ids), 4
        ),
        "targeted_state__random": round(
            jaccard(selections["targeted_state"].episode_ids, selections["random"].episode_ids), 4
        ),
    }
    summary = {
        "run_id": run_id,
        "seed_set": seed_set,
        "budget": cfg.data.budget,
        "n_failure_frames": int(len(failures.episode_id)),
        "n_pool_frames": int(len(pool_frames.episode_id)),
        "frames_by_arm": frames_by_arm,
        "frame_tolerance": cfg.select.frame_tolerance,
        "frame_imbalance": [{"arm_a": a, "arm_b": b, "rel_diff": round(d, 4)} for a, b, d in imbalanced],
        "jaccard": overlaps,
        "episode_ids": {arm: list(sel.episode_ids) for arm, sel in selections.items()},
    }
    summary_path = cfg.exp_dir / "selections" / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[select] jaccard overlaps: {overlaps}")
    if imbalanced:
        print(f"[select] WARNING frame imbalance (> {cfg.select.frame_tolerance:.0%}): {imbalanced}")
    return selections


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run random, targeted_clip, and targeted_state selectors.")
    ap.add_argument("--config", nargs="+", default=["configs/base.yaml"])
    ap.add_argument(
        "--run-id", default=None, help="baseline rollout run_id (default: baseline_s<first_seed>)"
    )
    ap.add_argument("--seed-set", default="selection")
    args = ap.parse_args(argv)
    cfg = load_config(*args.config)
    run_selections(cfg, run_id=args.run_id, seed_set=args.seed_set)
    return 0


if __name__ == "__main__":
    sys.exit(main())
