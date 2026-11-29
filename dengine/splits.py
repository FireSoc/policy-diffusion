"""Seeded initial-train / retrieval-pool split, plus eval and selection env-seed lists.

- The demo split is a seeded permutation of all episode IDs: the first `n_init` are the initial train
  set, the rest are the retrieval pool. Selectors may only draw from the pool.
- Env seeds are three contiguous, non-overlapping blocks: eval seeds (identical for every checkpoint,
  the only ones reported), selection seeds (only for the rollouts that drive curation), and dev seeds
  (only for tuning decisions such as the sampler and the step count).

CLI:  uv run python -m dengine.splits --config configs/base.yaml [configs/experiment/x.yaml]
      -> runs/<exp>/split.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from dengine.config import ExperimentConfig, SeedsConfig, load_config


@dataclass(frozen=True)
class Split:
    seed: int
    n_episodes: int
    init: tuple[int, ...]
    pool: tuple[int, ...]
    eval_seeds: tuple[int, ...]
    selection_seeds: tuple[int, ...]
    dev_seeds: tuple[int, ...]

    def to_json(self) -> dict:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    @classmethod
    def from_json(cls, d: dict) -> Split:
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def split_episodes(n_episodes: int, n_init: int, seed: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return (init, pool) episode IDs, each sorted. Deterministic in (n_episodes, n_init, seed)."""
    if not 0 < n_init < n_episodes:
        raise ValueError(f"n_init must be in (0, {n_episodes}), got {n_init}")
    perm = np.random.default_rng(seed).permutation(n_episodes)
    return tuple(sorted(int(i) for i in perm[:n_init])), tuple(sorted(int(i) for i in perm[n_init:]))


def env_seed_lists(s: SeedsConfig) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return (eval_seeds, selection_seeds, dev_seeds). Raises if any two blocks overlap."""
    ev = tuple(range(s.eval_start, s.eval_start + s.eval_n))
    sel = tuple(range(s.selection_start, s.selection_start + s.selection_n))
    dev = tuple(range(s.dev_start, s.dev_start + s.dev_n))
    if set(ev) & set(sel) or set(ev) & set(dev) or set(sel) & set(dev):
        raise ValueError("eval, selection and dev seed ranges overlap")
    return ev, sel, dev


def make_split(cfg: ExperimentConfig, n_episodes: int) -> Split:
    init, pool = split_episodes(n_episodes, cfg.data.n_init, cfg.seed)
    ev, sel, dev = env_seed_lists(cfg.seeds)
    return Split(cfg.seed, n_episodes, init, pool, ev, sel, dev)


def save_split(split: Split, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split.to_json(), indent=1))


def load_split(path: str | Path) -> Split:
    return Split.from_json(json.loads(Path(path).read_text()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/base.yaml"])
    args = ap.parse_args()
    cfg = load_config(*args.config)

    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    n = LeRobotDatasetMetadata(cfg.data.repo_id).total_episodes
    split = make_split(cfg, n)
    out = cfg.exp_dir / "split.json"
    if out.exists() and load_split(out) != split:
        raise SystemExit(f"{out} exists with a different split; refusing to overwrite")
    save_split(split, out)
    print(
        f"{out}: init={len(split.init)} pool={len(split.pool)} "
        f"eval_seeds={len(split.eval_seeds)} selection_seeds={len(split.selection_seeds)} "
        f"dev_seeds={len(split.dev_seeds)}"
    )


if __name__ == "__main__":
    main()
