"""Thin wrapper over `lerobot-train` for one (arm, training seed).

- Materialises the arm's dataset (initial set + selected pool demos) with subset-only stats.
- Runs `lerobot-train` with the pinned PushT recipe (decisions.md D3) into
  runs/<exp>/train/<arm>/seed<k>/.
- Resumes from the last checkpoint if a previous run was interrupted; skips if already finished.
- Appends wall-clock and GPU-hours to runs/<exp>/compute.csv.

CLI:  uv run python -m dengine.train --config configs/base.yaml --arm baseline --train-seed 0
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from dengine.config import ExperimentConfig, load_config, resolve_device
from dengine.data.subset import build_subset
from dengine.splits import Split, load_split, make_split, save_split

ARMS = ("baseline", "random", "targeted_clip", "targeted_state")

# Policy settings of the published lerobot/diffusion_pusht checkpoint that differ from LeRobot 0.7.0's
# DiffusionConfig defaults (decisions.md D3). Everything else (optimizer, scheduler, DDPM with 100 train
# timesteps, MIN_MAX state/action normalisation) already matches the recipe.
PUSHT_POLICY_ARGS = (
    "--policy.type=diffusion",
    "--policy.horizon=16",
    "--policy.n_action_steps=8",
    "--policy.crop_shape=[84,84]",
    "--policy.use_group_norm=true",
    "--policy.pretrained_backbone_weights=null",
    "--policy.use_separate_rgb_encoder_per_camera=false",
    "--policy.push_to_hub=false",
)


def run_dir(cfg: ExperimentConfig, arm: str, train_seed: int) -> Path:
    return cfg.exp_dir / "train" / arm / f"seed{train_seed}"


def checkpoint_path(cfg: ExperimentConfig, arm: str, train_seed: int) -> Path:
    """Final policy checkpoint, loadable with make_policy / from_pretrained."""
    return run_dir(cfg, arm, train_seed) / "checkpoints" / "last" / "pretrained_model"


def get_split(cfg: ExperimentConfig) -> Split:
    """Load runs/<exp>/split.json, creating it on first use."""
    path = cfg.exp_dir / "split.json"
    if path.exists():
        return load_split(path)
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    split = make_split(cfg, LeRobotDatasetMetadata(cfg.data.repo_id).total_episodes)
    save_split(split, path)
    return split


def arm_episodes(cfg: ExperimentConfig, arm: str, split: Split) -> list[int]:
    """Training episodes for an arm: the initial set, plus the arm's selected pool demos."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    if arm == "baseline":
        return list(split.init)
    sel_path = cfg.exp_dir / "selections" / f"{arm}.json"
    if not sel_path.exists():
        raise FileNotFoundError(f"{sel_path} not found; run selection for {arm} first")
    selected = json.loads(sel_path.read_text())["episode_ids"]
    if not set(selected) <= set(split.pool):
        raise ValueError(f"{arm} selected episodes outside the retrieval pool")
    if len(selected) != cfg.data.budget or len(set(selected)) != len(selected):
        raise ValueError(f"{arm} must select exactly {cfg.data.budget} distinct episodes")
    return sorted(split.init + tuple(selected))


def build_train_command(
    cfg: ExperimentConfig, dataset_root: Path, repo_id: str, out_dir: Path, train_seed: int, device: str
) -> list[str]:
    """The full lerobot-train command (pure function, unit-tested)."""
    t = cfg.train
    return [
        "lerobot-train",
        *PUSHT_POLICY_ARGS,
        f"--policy.device={device}",
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={dataset_root}",
        "--env.type=pusht",
        "--eval_steps=0",  # we evaluate with our own runner, on fixed seeds, after training
        "--env_eval_freq=0",  # disable periodic sim evals during training (LeRobot 0.7 default is 20000)
        f"--steps={t.steps}",
        f"--batch_size={t.batch_size}",
        f"--num_workers={t.num_workers}",
        f"--save_freq={t.save_freq}",
        f"--log_freq={t.log_freq}",
        f"--seed={train_seed}",
        f"--output_dir={out_dir}",
        f"--job_name={cfg.name}_{out_dir.parent.name}_{out_dir.name}",
        *t.extra_args,
    ]


def gpu_name(device: str) -> str:
    if device == "cuda":
        import torch

        return torch.cuda.get_device_name(0)
    return device


def log_compute(cfg: ExperimentConfig, row: dict) -> None:
    """Append one row to runs/<exp>/compute.csv (GPU-hours per run, CLAUDE.md rule 8)."""
    path = cfg.exp_dir / "compute.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def train(cfg: ExperimentConfig, arm: str, train_seed: int, device: str = "auto") -> Path:
    """Train one (arm, seed). Returns the final checkpoint path."""
    device = resolve_device(device if device != "auto" else cfg.train.device)
    out = run_dir(cfg, arm, train_seed)
    done_marker = out / "done.json"
    if done_marker.exists():
        print(f"[train] {out} already finished; skipping")
        return checkpoint_path(cfg, arm, train_seed)

    split = get_split(cfg)
    episodes = arm_episodes(cfg, arm, split)
    repo_id = f"local/{cfg.name}_{arm}"
    info = build_subset(cfg.data.repo_id, episodes, cfg.exp_dir / "datasets" / arm, repo_id)
    print(f"[train] {arm} seed{train_seed}: {len(info.episodes)} episodes, {info.n_frames} frames")
    print(f"[train] episode IDs: {list(info.episodes)}")

    cmd = build_train_command(cfg, info.root, repo_id, out, train_seed, device)
    last_cfg = checkpoint_path(cfg, arm, train_seed) / "train_config.json"
    if last_cfg.exists():
        # Interrupted run (e.g. preempted spot instance): continue from the last saved checkpoint.
        cmd = ["lerobot-train", f"--config_path={last_cfg}", "--resume=true"]
        print(f"[train] resuming from {last_cfg}")
    elif out.exists():
        raise FileExistsError(f"{out} exists without a checkpoint; delete it to retrain from scratch")

    out.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    t0 = time.time()
    subprocess.run(cmd, check=True)
    wall = time.time() - t0

    n_gpus = 1 if device == "cuda" else 0
    log_compute(
        cfg,
        {
            "started_at": started,
            "kind": "train",
            "arm": arm,
            "train_seed": train_seed,
            "device": device,
            "gpu": gpu_name(device),
            "n_gpus": n_gpus,
            "steps": cfg.train.steps,
            "wall_s": round(wall, 1),
            "gpu_hours": round(wall * n_gpus / 3600, 3),
        },
    )
    done_marker.write_text(
        json.dumps(
            {
                "config_hash": cfg.hash(),
                "episodes": list(info.episodes),
                "n_frames": info.n_frames,
                "wall_s": round(wall, 1),
            }
        )
    )
    return checkpoint_path(cfg, arm, train_seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/base.yaml"])
    ap.add_argument("--arm", default="baseline", choices=ARMS)
    ap.add_argument("--train-seed", type=int, default=None, help="default: every seed in train.seeds")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    cfg = load_config(*args.config)
    seeds = [args.train_seed] if args.train_seed is not None else list(cfg.train.seeds)
    for s in seeds:
        ckpt = train(cfg, args.arm, s, args.device)
        print(f"[train] checkpoint: {ckpt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
