"""CLIP embeddings for rollout and pool frames, cached on disk by frame key.

The model comes from the FiftyOne zoo (`open-clip-torch`, variant set by `analysis.clip_model` /
`analysis.clip_pretrained`). CLIP is only the curation tool; the policy never sees it.

Cache layout (one file per frame set and CLIP variant):

    runs/<exp>/embeddings/<model_tag>/<kind>.npz      kind in {"rollouts", "pool"}
        keys        (N,)   str      frame keys (path relative to the exp dir), sorted
        digests     (N,)   str      sha1 of each PNG's bytes when it was embedded
        embeddings  (N, D) float32  raw CLIP image embeddings (not L2-normalised; D = 512 for ViT-B-32)

A frame is re-embedded only if its key is missing or its PNG bytes changed (digest mismatch), so a
re-run is a pure cache hit and returns identical arrays. Entries whose PNG no longer exists are dropped.

Downstream code (selectors, orchestrator) should use `load_embeddings`, which returns plain numpy.

CLI:  uv run python -m dengine.analysis.embed --config configs/base.yaml [exp.yaml] [--only pool|rollouts]
"""

from __future__ import annotations

import argparse
import hashlib
import os
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from dengine.config import AnalysisConfig, ExperimentConfig, load_config, resolve_device

# Maps a batch of HWC uint8 RGB images to a (B, D) array. The real one wraps a FiftyOne zoo model;
# tests pass a cheap stub.
EmbedFn = Callable[[list[np.ndarray]], np.ndarray]

EMBEDDING_FIELD = "clip_embedding"


def model_tag(acfg: AnalysisConfig) -> str:
    """Directory-safe name of the CLIP variant, so different variants never share a cache."""
    return f"open_clip__{acfg.clip_model}__{acfg.clip_pretrained}".replace("/", "-")


def cache_path(exp_dir: str | Path, acfg: AnalysisConfig, kind: str) -> Path:
    return Path(exp_dir) / "embeddings" / model_tag(acfg) / f"{kind}.npz"


def load_embeddings(path: str | Path, keys: Sequence[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return `(keys, embeddings)`: (N,) str and (N, D) float32.

    With `keys=None`, everything in the cache, sorted by key. Otherwise exactly the requested keys in the
    requested order; raises KeyError if any is not cached.
    """
    with np.load(path) as z:
        all_keys, emb = z["keys"], z["embeddings"]
    if keys is None:
        return all_keys, emb
    index = {k: i for i, k in enumerate(all_keys)}
    missing = [k for k in keys if k not in index]
    if missing:
        raise KeyError(f"{len(missing)} keys not in {path}, e.g. {missing[:3]}")
    return np.asarray(keys), emb[[index[k] for k in keys]]


def _digest(path: str | Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def _read_image(path: str | Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))  # (H, W, 3) uint8


def _read_cache(path: Path) -> dict[str, tuple[str, np.ndarray]]:
    if not path.exists():
        return {}
    with np.load(path) as z:
        return {k: (d, e) for k, d, e in zip(z["keys"], z["digests"], z["embeddings"], strict=True)}


def _write_cache(path: Path, entries: dict[str, tuple[str, np.ndarray]]) -> None:
    keys = sorted(entries)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")  # np.savez appends .npz unless the name ends with it
    np.savez(
        tmp,
        keys=np.array(keys, dtype=str),
        digests=np.array([entries[k][0] for k in keys], dtype=str),
        embeddings=np.stack([entries[k][1] for k in keys]).astype(np.float32),
    )
    os.replace(tmp, path)  # atomic: an interrupted run never leaves a truncated cache


def embed_frames(
    frames: pd.DataFrame,
    exp_dir: str | Path,
    cache: str | Path,
    embed_fn: EmbedFn,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Embed the frames in `frames` (columns `frame_key`, `filepath`), using and updating `cache`.

    Returns `(keys, embeddings, n_computed)` in the row order of `frames`; `n_computed` is how many frames
    actually went through the model (0 on a full cache hit).
    """
    if frames.empty:
        raise ValueError("no frames to embed")
    cache = Path(cache)
    cached = _read_cache(cache)
    exp_dir = Path(exp_dir)
    entries = {k: v for k, v in cached.items() if (exp_dir / k).exists()}

    keys = frames["frame_key"].tolist()
    digests = [_digest(p) for p in frames["filepath"]]
    todo = [
        i
        for i, (k, d) in enumerate(zip(keys, digests, strict=True))
        if k not in entries or entries[k][0] != d
    ]

    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        images = [_read_image(frames["filepath"].iat[i]) for i in batch]
        emb = np.asarray(embed_fn(images), dtype=np.float32)  # (B, D)
        if emb.shape[0] != len(batch):
            raise RuntimeError(f"embed_fn returned {emb.shape[0]} rows for {len(batch)} images")
        for i, e in zip(batch, emb, strict=True):
            entries[keys[i]] = (digests[i], e)

    if todo or len(entries) != len(cached) or not cache.exists():
        _write_cache(cache, entries)
    return np.asarray(keys), np.stack([entries[k][1] for k in keys]), len(todo)


class ZooClipEmbedder:
    """`EmbedFn` backed by FiftyOne's zoo `open-clip-torch` model.

    The zoo's `clip-vit-base32-torch` (OpenAI TorchScript) cannot load on MPS (it casts to float64), so we
    use the open_clip build of the same weights, which runs on CPU, MPS and CUDA.
    """

    def __init__(self, acfg: AnalysisConfig):
        import fiftyone.zoo as foz

        self.device = resolve_device(acfg.device)
        self.model = foz.load_zoo_model(
            "open-clip-torch",
            clip_model=acfg.clip_model,
            pretrained=acfg.clip_pretrained,
            device=self.device,
        )

    def __call__(self, images: list[np.ndarray]) -> np.ndarray:
        with self.model:  # inference mode (no autograd) for the duration of the batch
            return self.model.embed_all(images)  # (B, D) float


def attach_embeddings(dataset, keys: np.ndarray, embeddings: np.ndarray) -> None:
    """Write embeddings into the FiftyOne dataset's `clip_embedding` field, matched by `frame_key`."""
    index = {k: i for i, k in enumerate(keys)}
    ds_keys = dataset.values("frame_key")
    missing = [k for k in ds_keys if k not in index]
    if missing:
        raise KeyError(f"{len(missing)} samples of {dataset.name} have no embedding, e.g. {missing[:3]}")
    dataset.set_values(EMBEDDING_FIELD, [embeddings[index[k]] for k in ds_keys])


def embed_kind(cfg: ExperimentConfig, kind: str, embed_fn: EmbedFn) -> tuple[np.ndarray, np.ndarray, int]:
    """Embed one frame set ("rollouts" or "pool") from disk, then attach to its FiftyOne dataset if present."""
    from dengine.analysis import fo_ingest

    if kind == "rollouts":
        frames = fo_ingest.rollout_frame_table(cfg.exp_dir)
    else:
        from dengine.splits import load_split

        frames = fo_ingest.pool_frame_table(cfg.exp_dir, load_split(cfg.exp_dir / "split.json").pool)
    path = cache_path(cfg.exp_dir, cfg.analysis, kind)
    keys, emb, n_new = embed_frames(frames, cfg.exp_dir, path, embed_fn, cfg.analysis.embed_batch_size)

    import fiftyone as fo

    name = fo_ingest.dataset_name(cfg.name, kind)
    if fo.dataset_exists(name):
        attach_embeddings(fo.load_dataset(name), keys, emb)
    return keys, emb, n_new


def main():
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/base.yaml"])
    ap.add_argument("--only", choices=["pool", "rollouts"], help="embed just one frame set")
    args = ap.parse_args()
    cfg = load_config(*args.config)

    embedder = ZooClipEmbedder(cfg.analysis)
    for kind in ("rollouts", "pool"):
        if args.only not in (None, kind):
            continue
        t0 = time.perf_counter()
        keys, emb, n_new = embed_kind(cfg, kind, embedder)
        dt = time.perf_counter() - t0
        print(
            f"{kind}: {len(keys)} frames, {n_new} embedded now ({len(keys) - n_new} cached), "
            f"shape {emb.shape}, {dt:.1f}s on {embedder.device} -> {cache_path(cfg.exp_dir, cfg.analysis, kind)}"
        )


if __name__ == "__main__":
    main()
