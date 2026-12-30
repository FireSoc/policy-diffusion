"""Typed experiment config loaded from YAML.

`load_config("configs/base.yaml", "configs/experiment/x.yaml")` deep-merges the experiment file over
the base. Unknown keys raise, so typos fail loudly instead of silently using a default.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    repo_id: str = "lerobot/pusht"
    keypoints_repo_id: str = "lerobot/pusht_keypoints"
    n_init: int = 50
    budget: int = 25


@dataclass(frozen=True)
class SeedsConfig:
    eval_start: int = 100_000
    eval_n: int = 300
    selection_start: int = 200_000
    selection_n: int = 200
    dev_start: int = 300_000  # tuning only (sampler, step count); never for reported results
    dev_n: int = 200


@dataclass(frozen=True)
class TrainConfig:
    seeds: tuple[int, ...] = (0, 1, 2)
    steps: int = 200_000
    batch_size: int = 64
    num_workers: int = 8
    device: str = "auto"
    save_freq: int = 25_000
    log_freq: int = 200
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvalConfig:
    batch_size: int = 50
    noise_scheduler: str = "DDPM"
    inference_steps: int = 100
    success_threshold: float = 0.95
    bootstrap_samples: int = 10_000


@dataclass(frozen=True)
class RolloutConfig:
    """Which frames the rollout logger saves as PNG (every step is always logged in steps.parquet)."""

    frame_every: int = 10  # every k-th step of every episode
    tail_every: int = 4  # from t_max_coverage to the end, every k'-th step (the stuck/regressing states)


@dataclass(frozen=True)
class AnalysisConfig:
    """Phase 3 curation: CLIP embeddings and failure clustering. CLIP is a curation tool, not the policy."""

    clip_model: str = "ViT-B-32"  # open_clip architecture, loaded via the FiftyOne zoo "open-clip-torch"
    clip_pretrained: str = "openai"  # open_clip weights tag
    embed_batch_size: int = 64
    device: str = "auto"
    failure_frame_stride: int = 1  # cluster every k-th step from t_max_coverage on (1 = every saved frame)
    cluster_method: str = "kmeans"  # kmeans | hdbscan (both on the CLIP embeddings, never on UMAP)
    n_clusters: int = 6  # kmeans only
    hdbscan_min_cluster_size: int = 10  # hdbscan only
    umap_neighbors: int = 15  # inspection plot only


@dataclass(frozen=True)
class HeuristicsConfig:
    """Failure-type thresholds (dengine/analysis/heuristics.py, docs/taxonomy.md).

    PROVISIONAL: set from gym-pusht's coverage geometry and one pretrained-checkpoint rollout on dev seeds,
    not yet from the baseline's own rollouts. Re-set them from the Phase 2 baseline rollouts and the
    hand labels before reporting (docs/decisions.md).
    """

    timeout_low_max_coverage: float = 0.5  # max coverage below this -> timeout_low
    push_away_drop: float = 0.2  # max - final coverage above this -> push_away
    rotation_min_deg: float = 1.0  # angle error at the peak above this ...
    position_near_px: float = 30.0  # ... with position error at most this -> rotation / wrong_orientation
    wrong_orientation_min_deg: float = 45.0  # angle error above this (position near) -> wrong_orientation
    translation_min_px: float = 1.0  # position error (block CoG) at the peak above this ...
    angle_near_deg: float = 10.0  # ... with angle error at most this -> translation_error
    stall_window: int = 20  # consecutive steps (2 s at 10 Hz) ...
    stall_action_std_px: float = 5.0  # ... with action spread below this ...
    stall_block_motion_px: float = 2.0  # ... and block (fastest corner) path length below this -> stall


@dataclass(frozen=True)
class SelectConfig:
    k_neighbors: int = 10  # pool frames each failure frame votes for
    min_cluster_size: int = 5  # failure frames a cluster needs to be guaranteed >= 1 demo
    frame_tolerance: float = 0.15  # flag arms whose added frame counts differ by more than this


@dataclass(frozen=True)
class PathsConfig:
    runs_dir: str = "runs"


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "base"
    seed: int = 0
    data: DataConfig = field(default_factory=DataConfig)
    seeds: SeedsConfig = field(default_factory=SeedsConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    heuristics: HeuristicsConfig = field(default_factory=HeuristicsConfig)
    select: SelectConfig = field(default_factory=SelectConfig)

    @property
    def exp_dir(self) -> Path:
        return Path(self.paths.runs_dir) / self.name

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def hash(self) -> str:
        """Short stable hash of the full config (used to detect stale outputs)."""
        blob = json.dumps(self.to_dict(), sort_keys=True, default=list)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _build(cls, values: dict[str, Any], where: str):
    """Construct dataclass `cls` from a dict, recursing into nested dataclasses; reject unknown keys."""
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(values) - set(fields)
    if unknown:
        raise ValueError(f"Unknown config key(s) in {where}: {sorted(unknown)}")
    kwargs = {}
    for name, value in values.items():
        default = (
            fields[name].default_factory()
            if fields[name].default_factory is not dataclasses.MISSING
            else None
        )
        if dataclasses.is_dataclass(default):
            kwargs[name] = _build(type(default), value or {}, f"{where}.{name}")
        elif isinstance(value, list):
            kwargs[name] = tuple(value)  # frozen dataclasses need hashable values
        else:
            kwargs[name] = value
    return cls(**kwargs)


def config_from_dict(values: dict[str, Any]) -> ExperimentConfig:
    return _build(ExperimentConfig, values, "config")


def load_config(*paths: str | Path) -> ExperimentConfig:
    """Load and deep-merge YAML files left to right (later files override earlier ones)."""
    merged: dict[str, Any] = {}
    for p in paths:
        with open(p) as f:
            merged = _deep_merge(merged, yaml.safe_load(f) or {})
    return config_from_dict(merged)


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(json.loads(json.dumps(cfg.to_dict(), default=list)), f, sort_keys=False)


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
