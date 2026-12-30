"""Rollout logger: per-episode and per-step records plus saved frames, in the layout of `dengine.data.schema`.

`RolloutLogger` plugs into the runner's `on_step` / `on_episode_end` hooks. Every env step becomes a row of
steps.parquet; every finished episode becomes a row of episodes.parquet built from the runner's own
`EpisodeResult`, so success, max coverage and t_max are by construction the numbers `eval.py` reports.

Frames: every `frame_every`-th step, plus every `tail_every`-th step from `t_max_coverage` to the end, plus
the last step. t_max is only known when the episode ends, so each episode's frames are buffered in memory
(at most 300 x 96x96x3 uint8 ≈ 8 MB per episode) and written when it finishes.

Output (run_id = <arm>_s<train_seed>):
    runs/<exp>/rollouts/<run_id>/<seed_set>/{episodes,steps}.parquet, meta.json
    runs/<exp>/frames/<episode_id>/<t:04d>.png

CLI:
  # an arm's checkpoint on the selection seeds -> runs/<exp>/rollouts/baseline_s0/selection/
  uv run python -m dengine.rollout.logger --config configs/base.yaml --arm baseline --train-seed 0 \
      --seed-set selection
  # any checkpoint on an explicit seed range, into an ad-hoc experiment dir (e.g. the pretrained check)
  uv run python -m dengine.rollout.logger --checkpoint runs/pretrained/checkpoint --arm pretrained \
      --seed-set dev --seed-start 300000 --n 50 --out runs/phase2_check
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dengine.config import ExperimentConfig, load_config, resolve_device
from dengine.data import schema
from dengine.rollout.runner import EpisodeResult


def frames_to_save(episode_length: int, t_max_coverage: int, frame_every: int, tail_every: int) -> list[int]:
    """Sorted step indices whose frames are saved for one episode."""
    if frame_every < 1 or tail_every < 1:
        raise ValueError("frame_every and tail_every must be >= 1")
    regular = range(0, episode_length, frame_every)
    tail = range(t_max_coverage, episode_length, tail_every)
    # The last frame shows where the episode ended up (e.g. how far the block was pushed away).
    return sorted({*regular, *tail, episode_length - 1})


@dataclass
class _EpisodeBuffer:
    steps: list[dict[str, Any]] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)  # frames[t]: (96, 96, 3) uint8


class RolloutLogger:
    """Collects one (run, seed set)'s rollouts via the runner hooks and writes them on `finish()`."""

    def __init__(
        self,
        exp_dir: str | Path,
        arm: str,
        train_seed: int,
        seed_set: str,
        frame_every: int,
        tail_every: int,
        success_threshold: float = 0.95,
    ):
        self.exp_dir = Path(exp_dir)
        self.arm, self.train_seed, self.seed_set = arm, train_seed, seed_set
        self.run_id = schema.make_run_id(arm, train_seed)
        self.frame_every, self.tail_every = frame_every, tail_every
        self.success_threshold = success_threshold
        self._open: dict[int, _EpisodeBuffer] = {}  # env_seed -> in-progress episode
        self._episodes: list[dict[str, Any]] = []
        self._steps: dict[str, list[dict[str, Any]]] = {}  # episode_id -> its step rows
        self.n_frames = 0

    def episode_id(self, env_seed: int) -> str:
        return schema.make_episode_id(self.run_id, self.seed_set, env_seed)

    # ---- runner hooks

    def on_step(
        self, env_seed: int, t: int, action: np.ndarray, obs: dict[str, Any], info: dict[str, Any]
    ) -> None:
        buf = self._open.setdefault(env_seed, _EpisodeBuffer())
        if t != len(buf.steps):
            raise RuntimeError(f"env seed {env_seed}: got step {t}, expected {len(buf.steps)}")
        buf.steps.append(
            {
                "episode_id": self.episode_id(env_seed),
                "t": t,
                "agent_pos": _floats(info["pos_agent"]),
                "block_pose": _floats(info["block_pose"]),
                "action": _floats(action),
                "coverage": float(info["coverage"]),
            }
        )
        # Copy: the env may reuse its render buffer between steps.
        buf.frames.append(np.array(obs["pixels"], dtype=np.uint8, copy=True))

    def on_episode_end(self, result: EpisodeResult) -> None:
        buf = self._open.pop(result.env_seed)
        if len(buf.steps) != result.episode_length:
            raise RuntimeError(
                f"env seed {result.env_seed}: {len(buf.steps)} steps logged, runner says "
                f"{result.episode_length}"
            )
        episode_id = self.episode_id(result.env_seed)
        self._episodes.append(
            {
                "episode_id": episode_id,
                "run_id": self.run_id,
                "arm": self.arm,
                "train_seed": self.train_seed,
                "seed_set": self.seed_set,
                **asdict(result),
            }
        )
        self._steps[episode_id] = buf.steps
        self._write_frames(episode_id, buf.frames, result)

    def _write_frames(self, episode_id: str, frames: list[np.ndarray], result: EpisodeResult) -> None:
        from PIL import Image

        # Start from an empty dir so a re-run with other frame settings leaves no stale frames behind.
        shutil.rmtree(schema.frame_path(self.exp_dir, episode_id, 0).parent, ignore_errors=True)
        for t in frames_to_save(
            result.episode_length, result.t_max_coverage, self.frame_every, self.tail_every
        ):
            path = schema.frame_path(self.exp_dir, episode_id, t)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frames[t]).save(path)
            self.n_frames += 1

    # ---- output

    @property
    def out_dir(self) -> Path:
        return schema.rollout_dir(self.exp_dir, self.run_id, self.seed_set)

    def finish(self, meta: dict[str, Any] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Validate and write steps.parquet, meta.json, then episodes.parquet (the completion marker)."""
        if self._open:
            raise RuntimeError(f"{len(self._open)} episodes never finished: {sorted(self._open)}")
        # Episodes finish in batch order; store them (and their steps) in env-seed order instead.
        episodes = pd.DataFrame(self._episodes).sort_values("env_seed", ignore_index=True)
        steps = pd.DataFrame([row for eid in episodes["episode_id"] for row in self._steps[eid]])
        schema.validate_episodes(episodes, self.success_threshold)
        schema.validate_steps(steps)
        schema.validate_consistency(episodes, steps)

        schema.write_table(steps, schema.STEP_SCHEMA, self.out_dir / "steps.parquet")
        meta = {
            **(meta or {}),
            "n_frames": self.n_frames,
            "frame_every": self.frame_every,
            "tail_every": self.tail_every,
            "success_rate": float(episodes["success"].mean()),
            "mean_max_coverage": float(episodes["max_coverage"].mean()),
        }
        (self.out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        schema.write_table(episodes, schema.EPISODE_SCHEMA, self.out_dir / "episodes.parquet")
        return episodes, steps


def _floats(v) -> list[float]:
    return np.asarray(v, dtype=float).ravel().tolist()


# ------------------------------------------------------------------------------------------------- run


def log_rollouts(
    cfg: ExperimentConfig,
    checkpoint: str | Path,
    env_seeds: Sequence[int],
    *,
    exp_dir: str | Path,
    arm: str,
    train_seed: int,
    seed_set: str,
    device: str,
    torch_seed: int = 0,
) -> dict:
    """Roll out `checkpoint` on `env_seeds` with the eval sampler and batch size, logging everything.

    Skips if this (run, seed set) is already logged with the same inputs; raises if it was logged with
    different ones, since the schema's path has no room for two versions. Returns the run's meta; a
    skipped call adds `"skipped": True`.
    """
    from dengine.eval import load_actor, sampler_tag
    from dengine.rollout.runner import run_episodes

    if len(env_seeds) == 0:
        raise ValueError("no env seeds to roll out")
    _check_seed_set(cfg, env_seeds, seed_set)
    e = cfg.eval
    logger = RolloutLogger(
        exp_dir,
        arm,
        train_seed,
        seed_set,
        cfg.rollout.frame_every,
        cfg.rollout.tail_every,
        e.success_threshold,
    )
    inputs = {
        "checkpoint": str(checkpoint),
        "arm": arm,
        "train_seed": train_seed,
        "seed_set": seed_set,
        "env_seeds": [int(s) for s in env_seeds],
        "sampler": sampler_tag(e.noise_scheduler, e.inference_steps),
        "batch_size": e.batch_size,
        "device": device,
        "torch_seed": torch_seed,
        "frame_every": cfg.rollout.frame_every,
        "tail_every": cfg.rollout.tail_every,
    }
    meta_path = logger.out_dir / "meta.json"
    if (logger.out_dir / "episodes.parquet").exists() and meta_path.exists():
        old = json.loads(meta_path.read_text())
        if {k: old.get(k) for k in inputs} != inputs:
            raise RuntimeError(f"{logger.out_dir} was logged with different inputs; delete it to re-run")
        print(f"[rollout] {logger.out_dir} already logged; skipping")
        return {**old, "skipped": True}  # in-memory only: tells callers not to log compute again

    actor = load_actor(checkpoint, device, e.noise_scheduler, e.inference_steps, torch_seed)
    t0 = time.time()
    run_episodes(
        actor,
        list(env_seeds),
        batch_size=e.batch_size,
        on_step=logger.on_step,
        on_episode_end=logger.on_episode_end,
    )
    wall = time.time() - t0
    logger.finish({**inputs, "wall_s": round(wall, 1), "s_per_episode": round(wall / len(env_seeds), 3)})
    return json.loads(meta_path.read_text())


def _check_seed_set(cfg: ExperimentConfig, env_seeds: Sequence[int], seed_set: str) -> None:
    """Refuse to label seeds with the wrong set (e.g. dev seeds as "selection")."""
    from dengine.splits import env_seed_lists

    ev, sel, dev = env_seed_lists(cfg.seeds)
    blocks = {"eval": ev, "selection": sel, "dev": dev}
    outside = set(env_seeds) - set(blocks[seed_set])
    if outside:
        raise ValueError(f"{len(outside)} env seeds are not in the {seed_set!r} block, e.g. {min(outside)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/base.yaml"])
    ap.add_argument("--arm", default="baseline")
    ap.add_argument("--train-seed", type=int, default=None, help="default: every seed in train.seeds")
    ap.add_argument("--seed-set", default="selection", choices=list(schema.SEED_SETS))
    ap.add_argument("--n", type=int, default=None, help="only the first n seeds of the set")
    ap.add_argument("--device", default="auto")
    # Ad-hoc mode: any checkpoint on an explicit seed range, into the experiment dir --out.
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--seed-start", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--noise-scheduler", default=None, help="override config (DDPM | DDIM)")
    ap.add_argument("--inference-steps", type=int, default=None, help="override config")
    args = ap.parse_args()
    cfg = load_config(*args.config)
    if args.noise_scheduler or args.inference_steps:
        e = replace(
            cfg.eval,
            noise_scheduler=args.noise_scheduler or cfg.eval.noise_scheduler,
            inference_steps=args.inference_steps or cfg.eval.inference_steps,
        )
        cfg = replace(cfg, eval=e)

    if args.checkpoint:
        if args.seed_start is None or args.n is None or args.out is None:
            ap.error("--checkpoint needs --seed-start, --n and --out")
        meta = log_rollouts(
            cfg,
            args.checkpoint,
            list(range(args.seed_start, args.seed_start + args.n)),
            exp_dir=args.out,
            arm=args.arm,
            train_seed=args.train_seed or 0,
            seed_set=args.seed_set,
            device=resolve_device(args.device),
        )
        _print_summary(meta)
        return 0

    from dengine.eval import arm_checkpoint_and_seeds
    from dengine.train import log_compute

    train_seeds = [args.train_seed] if args.train_seed is not None else list(cfg.train.seeds)
    device = resolve_device(args.device if args.device != "auto" else cfg.train.device)
    for ts in train_seeds:
        ckpt, env_seeds = arm_checkpoint_and_seeds(cfg, args.arm, ts, args.seed_set, args.n)
        meta = log_rollouts(
            cfg,
            ckpt,
            env_seeds,
            exp_dir=cfg.exp_dir,
            arm=args.arm,
            train_seed=ts,
            seed_set=args.seed_set,
            device=device,
        )
        if not meta.get("skipped"):
            n_gpus = 1 if device == "cuda" else 0
            log_compute(
                cfg,
                {
                    "started_at": "",
                    "kind": f"rollout_{args.seed_set}",
                    "arm": args.arm,
                    "train_seed": ts,
                    "device": device,
                    "gpu": device,
                    "n_gpus": n_gpus,
                    "steps": len(env_seeds),
                    "wall_s": meta["wall_s"],
                    "gpu_hours": round(meta["wall_s"] * n_gpus / 3600, 3),
                },
            )
        _print_summary(meta)
    return 0


def _print_summary(meta: dict) -> None:
    print(
        f"[rollout] {meta['arm']} seed{meta['train_seed']} {meta['seed_set']}: "
        f"{len(meta['env_seeds'])} episodes, {meta['n_frames']} frames, {meta['s_per_episode']} s/ep"
        f", success {meta['success_rate']:.3f}, mean max cov {meta['mean_max_coverage']:.3f}"
    )


if __name__ == "__main__":
    sys.exit(main())
