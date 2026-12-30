"""Fixed-seed evaluation: per-episode coverage/success, plus confidence intervals.

Statistics (pure functions, unit-tested):
- `wilson_ci`: 95% Wilson score interval for one checkpoint's success rate.
- `seed_mean_std`: mean ± sample std of success rate across training seeds.
- `pooled_bootstrap_ci`: CI of the arm's pooled success rate, resampling episodes with replacement
  *within each training seed* (stratified), so every resample keeps the same episodes per seed.
  Seed-to-seed variance is reported separately by `seed_mean_std`.

CLI:
  # an arm's checkpoint on the eval seeds (default) -> runs/<exp>/eval/<arm>/seed<k>/<seed_set>_<sampler>/
  uv run python -m dengine.eval --config configs/base.yaml --arm baseline --train-seed 0
  # any checkpoint on an explicit seed range (e.g. the pretrained sanity check)
  uv run python -m dengine.eval --checkpoint runs/pretrained/checkpoint --seed-start 1000 --n 50 \
      --out runs/pretrained/eval_ours
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

from dengine.config import ExperimentConfig, load_config, resolve_device

# ---------------------------------------------------------------------------------------------- stats


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for k successes out of n trials (default 95%)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def seed_mean_std(rates: Sequence[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (ddof=1) across training seeds; std is 0 for one seed."""
    r = np.asarray(rates, dtype=float)
    return float(r.mean()), float(r.std(ddof=1)) if len(r) > 1 else 0.0


def pooled_bootstrap_ci(
    successes_per_seed: Sequence[Sequence[bool]], n_boot: int = 10_000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap CI of the pooled success rate, resampling episodes within each seed."""
    rng = np.random.default_rng(seed)
    groups = [np.asarray(s, dtype=float) for s in successes_per_seed]
    total = sum(len(g) for g in groups)
    # For each group draw an (n_boot, len(g)) matrix of resampled episodes and sum successes per row.
    boot_sums = sum(rng.choice(g, size=(n_boot, len(g)), replace=True).sum(axis=1) for g in groups)
    stats = boot_sums / total
    alpha = (1 - level) / 2
    return float(np.quantile(stats, alpha)), float(np.quantile(stats, 1 - alpha))


def summarize_episodes(success: Sequence[bool], max_coverage: Sequence[float]) -> dict:
    """Summary for one checkpoint on one seed set."""
    k, n = int(np.sum(success)), len(success)
    lo, hi = wilson_ci(k, n)
    return {
        "n_episodes": n,
        "n_success": k,
        "success_rate": k / n,
        "success_wilson95": [lo, hi],
        "mean_max_coverage": float(np.mean(max_coverage)),
    }


def summarize_arm(successes_per_seed: Sequence[Sequence[bool]], n_boot: int = 10_000, seed: int = 0) -> dict:
    """Arm-level summary across training seeds."""
    rates = [float(np.mean(s)) for s in successes_per_seed]
    mean, std = seed_mean_std(rates)
    return {
        "per_seed_success_rate": rates,
        "success_mean": mean,
        "success_std": std,
        "pooled_success_rate": float(
            np.mean(np.concatenate([np.asarray(s, float) for s in successes_per_seed]))
        ),
        "pooled_bootstrap95": list(pooled_bootstrap_ci(successes_per_seed, n_boot=n_boot, seed=seed)),
    }


# ----------------------------------------------------------------------------------------------- eval


def sampler_tag(noise_scheduler: str, inference_steps: int) -> str:
    return f"{noise_scheduler.lower()}{inference_steps}"


def load_actor(
    checkpoint: str | Path, device: str, noise_scheduler: str, inference_steps: int, torch_seed: int
):
    """Seed torch and load `checkpoint` as a runner `Actor`. Shared by eval and the rollout logger so both
    draw identical diffusion noise for the same (checkpoint, seeds, batch size, device)."""
    import torch

    from dengine.rollout.runner import LeRobotActor

    # Diffusion sampling draws Gaussian noise from torch's global RNG: seed it so rollouts are reproducible.
    torch.manual_seed(torch_seed)
    return LeRobotActor(checkpoint, device, noise_scheduler, inference_steps)


def arm_checkpoint_and_seeds(
    cfg: ExperimentConfig, arm: str, train_seed: int, seed_set: str, n: int | None, step: int | None = None
) -> tuple[Path, list[int]]:
    """The (arm, training seed) checkpoint, and the env seeds of `seed_set` (first `n` only, if given).

    `step` picks an intermediate checkpoint (checkpoints/<step:06d>/) instead of the last one.
    """
    from dengine.train import checkpoint_path, get_split

    split = get_split(cfg)
    seeds = {"eval": split.eval_seeds, "selection": split.selection_seeds, "dev": split.dev_seeds}[seed_set]
    seeds = list(seeds[:n]) if n else list(seeds)
    ckpt = checkpoint_path(cfg, arm, train_seed)
    if step:
        ckpt = ckpt.parent.parent / f"{step:06d}" / "pretrained_model"
    return ckpt, seeds


def evaluate_checkpoint(
    checkpoint: str | Path,
    env_seeds: Sequence[int],
    out_dir: str | Path,
    *,
    device: str,
    batch_size: int,
    noise_scheduler: str,
    inference_steps: int,
    torch_seed: int = 0,
    meta: dict | None = None,
) -> dict:
    """Roll out `checkpoint` on `env_seeds`; write episodes.parquet + summary.json to `out_dir`."""
    import pandas as pd

    from dengine.rollout.runner import run_episodes

    out_dir = Path(out_dir)
    if (out_dir / "summary.json").exists():
        print(f"[eval] {out_dir} already evaluated; skipping")
        return json.loads((out_dir / "summary.json").read_text())

    actor = load_actor(checkpoint, device, noise_scheduler, inference_steps, torch_seed)
    t0 = time.time()
    results = run_episodes(actor, list(env_seeds), batch_size=batch_size)
    wall = time.time() - t0

    df = pd.DataFrame([asdict(r) for r in results])
    for k, v in (meta or {}).items():
        df[k] = v
    summary = summarize_episodes(df["success"].tolist(), df["max_coverage"].tolist())
    summary.update(
        {
            "checkpoint": str(checkpoint),
            "sampler": sampler_tag(noise_scheduler, inference_steps),
            "env_seeds": [int(env_seeds[0]), int(env_seeds[-1])],
            "batch_size": batch_size,
            "device": device,
            "torch_seed": torch_seed,
            "wall_s": round(wall, 1),
            "s_per_episode": round(wall / len(results), 3),
            **(meta or {}),
        }
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "episodes.parquet", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def eval_arm_seed(
    cfg: ExperimentConfig,
    arm: str,
    train_seed: int,
    seed_set: str = "eval",
    n: int | None = None,
    device="auto",
    step: int | None = None,
) -> dict:
    """Evaluate one trained (arm, seed) checkpoint on the experiment's eval, selection or dev seeds.

    `step` picks an intermediate checkpoint (checkpoints/<step:06d>/) instead of the last one.
    """
    from dengine.train import log_compute

    ckpt, seeds = arm_checkpoint_and_seeds(cfg, arm, train_seed, seed_set, n, step)
    e = cfg.eval
    tag = sampler_tag(e.noise_scheduler, e.inference_steps)
    suffix = (f"_n{n}" if n else "") + (f"_step{step}" if step else "")
    out = cfg.exp_dir / "eval" / arm / f"seed{train_seed}" / f"{seed_set}_{tag}{suffix}"
    already = (out / "summary.json").exists()
    device = resolve_device(device if device != "auto" else cfg.train.device)
    summary = evaluate_checkpoint(
        ckpt,
        seeds,
        out,
        device=device,
        batch_size=e.batch_size,
        noise_scheduler=e.noise_scheduler,
        inference_steps=e.inference_steps,
        meta={"arm": arm, "train_seed": train_seed, "seed_set": seed_set, "train_step": step or "last"},
    )
    if not already:
        n_gpus = 1 if device == "cuda" else 0
        log_compute(
            cfg,
            {
                "started_at": "",
                "kind": f"eval_{seed_set}",
                "arm": arm,
                "train_seed": train_seed,
                "device": device,
                "gpu": device,
                "n_gpus": n_gpus,
                "steps": len(seeds),
                "wall_s": summary["wall_s"],
                "gpu_hours": round(summary["wall_s"] * n_gpus / 3600, 3),
            },
        )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/base.yaml"])
    ap.add_argument("--arm", default="baseline")
    ap.add_argument("--train-seed", type=int, default=None, help="default: every seed in train.seeds")
    ap.add_argument("--seed-set", default="eval", choices=["eval", "selection", "dev"])
    ap.add_argument("--step", type=int, default=None, help="intermediate checkpoint step (default: last)")
    ap.add_argument("--n", type=int, default=None, help="only the first n seeds of the set")
    ap.add_argument("--device", default="auto")
    # Ad-hoc mode: any checkpoint on an explicit seed range.
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--seed-start", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--noise-scheduler", default=None, help="override config (DDPM | DDIM)")
    ap.add_argument("--inference-steps", type=int, default=None, help="override config")
    args = ap.parse_args()
    cfg = load_config(*args.config)
    if args.noise_scheduler or args.inference_steps:
        from dataclasses import replace

        e = replace(
            cfg.eval,
            noise_scheduler=args.noise_scheduler or cfg.eval.noise_scheduler,
            inference_steps=args.inference_steps or cfg.eval.inference_steps,
        )
        cfg = replace(cfg, eval=e)

    if args.checkpoint:
        if args.seed_start is None or args.n is None or args.out is None:
            ap.error("--checkpoint needs --seed-start, --n and --out")
        s = evaluate_checkpoint(
            args.checkpoint,
            list(range(args.seed_start, args.seed_start + args.n)),
            args.out,
            device=resolve_device(args.device),
            batch_size=cfg.eval.batch_size,
            noise_scheduler=cfg.eval.noise_scheduler,
            inference_steps=cfg.eval.inference_steps,
        )
        print(json.dumps(s, indent=2))
        return 0

    seeds = [args.train_seed] if args.train_seed is not None else list(cfg.train.seeds)
    per_seed = []
    for ts in seeds:
        s = eval_arm_seed(cfg, args.arm, ts, args.seed_set, args.n, args.device, args.step)
        lo, hi = s["success_wilson95"]
        print(
            f"[eval] {args.arm} seed{ts}: success {s['success_rate']:.3f} [{lo:.3f}, {hi:.3f}] "
            f"mean max cov {s['mean_max_coverage']:.3f} ({s['s_per_episode']} s/ep)"
        )
        per_seed.append(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
