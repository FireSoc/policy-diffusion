"""Phase 0 spike: recover T-block pose (x, y, theta) for lerobot/pusht demos.

1. Check lerobot/pusht and lerobot/pusht_keypoints are frame-aligned (same state/action per index).
2. Fit a rigid transform from the T's local corner coordinates to the stored 16-d keypoints
   -> block pose per frame. Report the fit residual (pixels in the 512x512 sim frame).
3. Validate: put the sim in the recovered state, render a 96x96 observation, compare to the
   recorded dataset image.

Usage: uv run python scripts/spike_demo_pose.py --n-check 200 --seed 0
"""

import argparse

import gym_pusht  # noqa: F401  (registers the env)
import gymnasium as gym
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def local_tee_corners(env) -> np.ndarray:
    """(8, 2) T corners in the block's local frame, in get_keypoints order."""
    pts = [np.array(v) for s in env.unwrapped._block_shapes for v in s.get_vertices()]
    return np.vstack(pts)


def fit_pose(local: np.ndarray, world: np.ndarray) -> tuple[np.ndarray, float]:
    """2D Kabsch: find (x, y, theta) with world ≈ R(theta) @ local + [x, y]. Returns pose, rms residual."""
    lc, wc = local.mean(0), world.mean(0)
    h = (local - lc).T @ (world - wc)  # 2x2 cross-covariance
    theta = np.arctan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    r = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    t = wc - r @ lc
    resid = np.sqrt(((local @ r.T + t - world) ** 2).sum(1).mean())
    return np.array([t[0], t[1], theta]), float(resid)


def save_pair(out_dir, k, rec, sim):
    import os

    import cv2

    os.makedirs(out_dir, exist_ok=True)
    diff = np.abs(rec - sim)
    row = np.hstack([rec, sim, diff]).astype(np.uint8)
    row = cv2.resize(row, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(f"{out_dir}/pose_render_{k}.png", cv2.cvtColor(row, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-check", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-dir", default="runs/phase0", help="write a few recorded|rendered|diff PNGs here")
    args = ap.parse_args()

    img_ds = LeRobotDataset("lerobot/pusht")
    kp_ds = LeRobotDataset("lerobot/pusht_keypoints")
    assert len(img_ds) == len(kp_ds), (len(img_ds), len(kp_ds))

    # --- 1. alignment, checked on all frames via the underlying tables (no video decode) ---
    a, b = img_ds.hf_dataset, kp_ds.hf_dataset
    for col in ["observation.state", "action", "episode_index", "frame_index"]:
        x = torch.stack([torch.as_tensor(v) for v in a[col]]).float()
        y = torch.stack([torch.as_tensor(v) for v in b[col]]).float()
        print(f"[align] {col}: max abs diff = {(x - y).abs().max().item():.3e}")

    # --- 2. pose fit on all frames ---
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    env.reset(seed=args.seed)
    local = local_tee_corners(env)
    kps = (
        torch.stack([torch.as_tensor(v) for v in b["observation.environment_state"]])
        .numpy()
        .reshape(-1, 8, 2)
    )
    poses, resids = zip(*(fit_pose(local, k) for k in kps), strict=True)
    resids = np.array(resids)
    print(f"[fit] rms residual px: median={np.median(resids):.2e} max={resids.max():.2e}")

    # --- 3. render check on a random sample of frames ---
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(img_ds), size=min(args.n_check, len(img_ds)), replace=False)
    u = env.unwrapped
    errs = []
    for i in idx:
        item = img_ds[int(i)]
        # dataset image: (3, 96, 96) float in [0,1] -> (96, 96, 3) uint8-scale
        rec = (item["observation.image"].permute(1, 2, 0).numpy() * 255).astype(np.float32)
        x, y, th = poses[i]
        u.agent.position = item["observation.state"].numpy().tolist()
        u.block.angle = th  # set angle BEFORE position so the body origin lands exactly at (x, y)
        u.block.position = [x, y]
        # pymunk caches shape world coords until the next physics step; refresh them without simulating.
        u.space.reindex_shapes_for_body(u.agent)
        u.space.reindex_shapes_for_body(u.block)
        sim = u._render(visualize=False).astype(np.float32)  # (96, 96, 3) uint8 -> float
        if args.save_dir and len(errs) < 4:
            save_pair(args.save_dir, len(errs), rec, sim)
        errs.append(np.abs(sim - rec).mean())
    errs = np.array(errs)
    print(
        f"[render] mean abs pixel err (0-255) over {len(idx)} frames: "
        f"median={np.median(errs):.2f} p95={np.percentile(errs, 95):.2f} max={errs.max():.2f}"
    )
    # Reference: how different are two *unrelated* frames? (sanity scale for the number above)
    j = rng.permutation(idx)
    ref = np.mean(
        [
            np.abs(img_ds[int(p)]["observation.image"] - img_ds[int(q)]["observation.image"]).mean().item()
            * 255
            for p, q in zip(idx[:50], j[:50], strict=True)
        ]
    )
    print(f"[render] reference: unrelated-frame mean abs err = {ref:.2f}")


if __name__ == "__main__":
    main()
