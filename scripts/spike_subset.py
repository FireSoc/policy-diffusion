"""Phase 0 spike: build a local LeRobot dataset containing only chosen episodes.

`lerobot-train --dataset.episodes=[...]` filters frames but keeps the full dataset's stats.json
(computed over all 206 episodes, i.e. including the retrieval pool). `dataset_tools.delete_episodes`
instead writes a new local dataset whose stats are aggregated from the kept episodes only.

Usage: uv run python scripts/spike_subset.py --n 10 --seed 0 --out runs/phase0/subset_ds
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
from lerobot.datasets.dataset_tools import delete_episodes
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/phase0/subset_ds")
    args = ap.parse_args()

    src = LeRobotDataset("lerobot/pusht")
    rng = np.random.default_rng(args.seed)
    keep = sorted(rng.choice(src.meta.total_episodes, size=args.n, replace=False).tolist())
    drop = [i for i in range(src.meta.total_episodes) if i not in keep]

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    t0 = time.time()
    sub = delete_episodes(src, drop, output_dir=out, repo_id="local/pusht_subset_spike")
    dt = time.time() - t0

    # New dataset renumbers episodes 0..n-1 in original order -> keep the mapping ourselves.
    mapping = {new: orig for new, orig in enumerate(keep)}
    (out / "source_episodes.json").write_text(json.dumps({"source": "lerobot/pusht", "episodes": keep}))

    exp_frames = int(sum(src.meta.episodes["length"][i] for i in keep))
    print(f"kept original episodes: {keep}")
    print(
        f"built in {dt:.1f}s: episodes={sub.meta.total_episodes} frames={sub.meta.total_frames} (expected {exp_frames})"
    )
    for key in ["observation.state", "action"]:
        g, s = src.meta.stats[key], sub.meta.stats[key]
        print(
            f"{key}: full min={np.round(g['min'], 1)} max={np.round(g['max'], 1)} | "
            f"subset min={np.round(s['min'], 1)} max={np.round(s['max'], 1)}"
        )

    # Spot-check content: first frame of each kept episode matches the source exactly.
    for new, orig in list(mapping.items())[:3]:
        a = sub[int(sub.meta.episodes["dataset_from_index"][new])]
        b = src[int(src.meta.episodes["dataset_from_index"][orig])]
        img_err = (a["observation.image"] - b["observation.image"]).abs().mean().item() * 255
        st_err = (a["observation.state"] - b["observation.state"]).abs().max().item()
        print(
            f"episode new={new} orig={orig}: state max diff={st_err:.2e}, image mean abs diff={img_err:.2f}/255"
        )


if __name__ == "__main__":
    main()
