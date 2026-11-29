"""Phase 0: where does rollout time go? Profiles one checkpoint outside lerobot-eval.

Runs `--batch` raw gym-pusht envs in lockstep (same obs path as LeRobot's eval: canonical_observation
-> prepare_canonical_observation -> preprocessor -> select_action -> postprocessor) and times:
  - env.step for all envs
  - observation prep + preprocessor
  - select_action calls that run the denoiser ("replan", every n_action_steps=8 steps)
  - select_action calls that just pop a queued action
No videos, no rendering beyond the 96x96 observation.

Usage:
  uv run python scripts/profile_inference.py --checkpoint runs/pretrained/checkpoint \
      --device mps --batch 10 --steps 48 --scheduler DDPM --inference-steps 100
"""

import argparse
import json
import os
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import gym_pusht  # noqa: E402,F401
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.envs.configs import PushtEnvConfig  # noqa: E402
from lerobot.envs.utils import prepare_canonical_observation  # noqa: E402
from lerobot.policies import make_policy, make_pre_post_processors  # noqa: E402
from lerobot.sim.integrations.utils import canonical_observation  # noqa: E402


def sync(device: str):
    """GPU calls are asynchronous; wait for them so wall-clock timings are real."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="runs/pretrained/checkpoint")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--steps", type=int, default=48, help="env steps to time (multiple of 8 recommended)")
    ap.add_argument("--scheduler", default="DDPM", choices=["DDPM", "DDIM"])
    ap.add_argument("--inference-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="optional JSON path for the timing summary")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    env_cfg = PushtEnvConfig()
    cfg = PreTrainedConfig.from_pretrained(args.checkpoint)
    cfg.pretrained_path = args.checkpoint
    cfg.device = args.device
    cfg.noise_scheduler_type = args.scheduler
    cfg.num_inference_steps = args.inference_steps
    policy = make_policy(cfg, env_cfg=env_cfg)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=args.checkpoint,
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )

    envs = [
        gym.make(env_cfg.gym_id, disable_env_checker=True, **env_cfg.gym_kwargs) for _ in range(args.batch)
    ]
    raw = [e.reset(seed=args.seed + i)[0] for i, e in enumerate(envs)]
    policy.reset()

    t = {"env_step": [], "prep": [], "replan": [], "queued": [], "post": []}
    with torch.inference_mode():
        for step in range(args.steps):
            t0 = time.perf_counter()
            obs = [canonical_observation(r) for r in raw]
            # Stack per-env dicts into a batch: image (B, 96, 96, 3) uint8, state (B, 2) float32.
            batch = {k: np.stack([o[k] for o in obs]) for k in obs[0]}
            batch = prepare_canonical_observation(batch)  # image -> (B, 3, 96, 96) float in [0, 1]
            batch["task"] = [""] * args.batch
            batch = pre(batch)  # normalise + move to device
            sync(args.device)
            t1 = time.perf_counter()
            replan = len(policy._queues["action"]) == 0 if policy._queues else True
            action = policy.select_action(batch)  # (B, 2), normalised
            sync(args.device)
            t2 = time.perf_counter()
            action = post(action).cpu().numpy()  # (B, 2) in sim pixels
            t3 = time.perf_counter()
            raw = [e.step(a)[0] for e, a in zip(envs, action, strict=True)]
            t4 = time.perf_counter()
            if step == 0:
                continue  # first call includes warm-up (kernel compilation, allocations)
            t["prep"].append(t1 - t0)
            t["replan" if replan else "queued"].append(t2 - t1)
            t["post"].append(t3 - t2)
            t["env_step"].append(t4 - t3)

    per_step = {k: float(np.sum(v)) / (args.steps - 1) for k, v in t.items()}
    total = sum(per_step.values())
    summary = {
        "device": args.device,
        "batch": args.batch,
        "scheduler": f"{args.scheduler}-{args.inference_steps}",
        "mean_replan_call_s": float(np.mean(t["replan"])) if t["replan"] else None,
        "mean_queued_call_s": float(np.mean(t["queued"])) if t["queued"] else None,
        "per_env_step_s": {k: round(v, 5) for k, v in per_step.items()},
        "share": {k: round(v / total, 3) for k, v in per_step.items()},
        # One episode = up to 300 steps; all `batch` envs advance together.
        "est_s_per_episode_at_300_steps": round(total * 300 / args.batch, 2),
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
