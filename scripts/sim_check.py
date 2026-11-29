"""Run one headless PushT episode and save frames.

The env is built from LeRobot's own PushtEnvConfig (gym id + gym kwargs), but as a raw gym env:
LeRobot 0.7's LocalVectorEnv drops every info key except is_success, and we need block_pose and
coverage. Observations are mapped to policy keys with LeRobot's canonical_observation, exactly as
its vector env does. Random actions; `make sim-check` runs it.

Usage: uv run python scripts/sim_check.py --seed 0 --out runs/sim_check
"""

import argparse
import json
import os
import time

# Headless pygame: no window / display needed (matters on GPU nodes without X).
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import gym_pusht  # noqa: E402,F401  (registers gym_pusht/PushT-v0)
import gymnasium as gym  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
from lerobot.envs.configs import PushtEnvConfig  # noqa: E402
from lerobot.sim.integrations.utils import canonical_observation  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/sim_check")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cfg = PushtEnvConfig()
    env = gym.make(cfg.gym_id, disable_env_checker=True, **cfg.gym_kwargs)
    raw_obs, info = env.reset(seed=args.seed)
    obs = canonical_observation(raw_obs)  # {"observation.image": (96,96,3) uint8, "observation.state": (2,)}
    rng = np.random.default_rng(args.seed)

    imageio.imwrite(f"{args.out}/frame_t0.png", obs["observation.image"])
    t0 = time.time()
    steps, max_cov = 0, 0.0
    terminated = truncated = False
    while not (terminated or truncated):
        action = rng.uniform(0, 512, size=2)  # target pusher (x, y) in sim pixels
        raw_obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        max_cov = max(max_cov, float(info["coverage"]))
    dt = time.time() - t0
    obs = canonical_observation(raw_obs)
    imageio.imwrite(f"{args.out}/frame_last.png", obs["observation.image"])
    summary = {
        "gym_id": cfg.gym_id,
        "gym_kwargs": cfg.gym_kwargs,
        "policy_obs": {k: [list(v.shape), str(v.dtype)] for k, v in obs.items()},
        "info_keys": sorted(info),
        "block_pose_last": np.asarray(info["block_pose"]).round(2).tolist(),
        "goal_pose": np.asarray(info["goal_pose"]).round(4).tolist(),
        "steps": steps,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "max_coverage": round(max_cov, 4),
        "sim_steps_per_s": round(steps / dt, 1),
    }
    with open(f"{args.out}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    env.close()


if __name__ == "__main__":
    main()
