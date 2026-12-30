"""Phase 6 experiment orchestrator: resumable end-to-end pipeline with bounded GPU concurrency."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from dengine.analysis.agreement import cluster_type_agreement
from dengine.analysis.cluster import run as run_cluster
from dengine.analysis.embed import ZooClipEmbedder, embed_kind
from dengine.analysis.fo_ingest import ingest_pool, ingest_rollouts
from dengine.analysis.heuristics import classify_failures
from dengine.analysis.report import eval_episodes_path, summarize_experiment
from dengine.config import ExperimentConfig, load_config, resolve_device
from dengine.data.schema import make_run_id, read_episodes, read_steps, rollout_dir
from dengine.eval import eval_arm_seed
from dengine.rollout.logger import log_rollouts
from dengine.select.run import run_selections
from dengine.train import ARMS, checkpoint_path, get_split, run_dir

STAGES = (
    "split",
    "train_baseline",
    "selection_rollouts",
    "analyze",
    "select",
    "train_arms",
    "eval_all",
    "report",
)


def _contingency_to_json(df) -> dict[str, dict[str, int]]:
    return {str(col): {str(idx): int(val) for idx, val in df[col].items()} for col in df.columns}


def build_train_jobs(arms: list[str], seeds: list[int], interleave: bool = True) -> list[tuple[str, int]]:
    if not interleave:
        return [(a, s) for a in arms for s in seeds]
    return [(a, s) for s in seeds for a in arms]


def run_training_queue(
    config_paths: list[str],
    cfg: ExperimentConfig,
    jobs: list[tuple[str, int]],
    *,
    concurrency: int = 1,
    device: str = "auto",
    eval_after: bool = True,
    log_dir: Path | None = None,
    stop_step: int | None = None,
) -> list[tuple[str, int, int]]:
    pending = [(arm, seed) for arm, seed in jobs if not (run_dir(cfg, arm, seed) / "done.json").exists()]
    if not pending:
        print("[loop] All requested training jobs already completed.")
        return []
    log_dir = log_dir or (cfg.exp_dir / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    active: list[tuple[str, int, subprocess.Popen, object]] = []
    results: list[tuple[str, int, int]] = []
    while pending or active:
        while pending and len(active) < concurrency:
            arm, seed = pending.pop(0)
            cmd = [
                sys.executable,
                "-m",
                "dengine.train",
                "--config",
                *config_paths,
                "--arm",
                arm,
                "--train-seed",
                str(seed),
                "--device",
                device,
            ]
            if stop_step is not None:
                cmd.extend(["--stop-step", str(stop_step)])
            lpath = log_dir / f"train_{arm}_s{seed}.log"
            lf = open(lpath, "a")
            print(f"[loop] launching train {arm} seed{seed} -> {lpath}", flush=True)
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            active.append((arm, seed, proc, lf))
        time.sleep(5)
        still_active = []
        for arm, seed, proc, lf in active:
            rc = proc.poll()
            if rc is None:
                still_active.append((arm, seed, proc, lf))
            else:
                lf.close()
                results.append((arm, seed, rc))
                print(f"[loop] finished train {arm} seed{seed} (exit={rc})", flush=True)
                if rc != 0:
                    raise RuntimeError(f"Training failed for {arm} seed{seed} with exit code {rc}")
                if eval_after and not eval_episodes_path(cfg, arm, seed, "eval", step=stop_step).exists():
                    print(f"[loop] evaluating {arm} seed{seed} on eval seeds...", flush=True)
                    eval_arm_seed(cfg, arm, seed, seed_set="eval", device=device, step=stop_step)
        active = still_active
    return results


def run_selection_rollouts(
    cfg: ExperimentConfig,
    baseline_seed: int = 0,
    device: str = "auto",
    step: int | None = None,
) -> Path:
    run_id = make_run_id("baseline", baseline_seed)
    rdir = rollout_dir(cfg.exp_dir, run_id, "selection")
    if (rdir / "episodes.parquet").exists() and (rdir / "steps.parquet").exists():
        print(f"[loop] selection rollouts already exist at {rdir}; skipping")
        return rdir
    split = get_split(cfg)
    ckpt = checkpoint_path(cfg, "baseline", baseline_seed, step=step)
    print(f"[loop] selection rollouts using checkpoint: {ckpt}", flush=True)
    dev = resolve_device(device if device != "auto" else cfg.train.device)
    log_rollouts(
        cfg,
        ckpt,
        split.selection_seeds,
        exp_dir=cfg.exp_dir,
        arm="baseline",
        train_seed=baseline_seed,
        seed_set="selection",
        device=dev,
    )
    return rdir


def run_analysis(cfg: ExperimentConfig, baseline_seed: int = 0) -> dict:
    split = get_split(cfg)
    run_id = make_run_id("baseline", baseline_seed)
    ingest_pool(cfg, split.pool)
    ingest_rollouts(cfg)
    embedder = ZooClipEmbedder(cfg.analysis)
    embed_kind(cfg, "pool", embedder)
    embed_kind(cfg, "rollouts", embedder)
    cluster_table = run_cluster(cfg, run_id=run_id, seed_set="selection")
    rdir = rollout_dir(cfg.exp_dir, run_id, "selection")
    episodes = read_episodes(rdir / "episodes.parquet")
    steps = read_steps(rdir / "steps.parquet")
    heur_df = classify_failures(episodes, steps, cfg.heuristics)
    analysis_dir = cfg.exp_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    heur_out = heur_df.reset_index()
    heur_out["secondary"] = heur_out["secondary"].apply(list)
    heur_out.to_parquet(analysis_dir / "heuristics.parquet", index=False)

    summary: dict = {
        "run_id": run_id,
        "n_episodes": int(len(episodes)),
        "n_failures": int(len(heur_df)),
        "n_failure_frames": int(len(cluster_table)),
        "primary_type_counts": {str(k): int(v) for k, v in heur_df["primary"].value_counts().items()},
    }
    if len(cluster_table) > 0 and len(heur_df) > 0:
        ep_types = heur_df["primary"]
        ag_frame = cluster_type_agreement(cluster_table, ep_types, level="frame")
        ag_ep = cluster_type_agreement(cluster_table, ep_types, level="episode")
        summary.update(
            {
                "frame_level_ari": round(float(ag_frame.ari), 4),
                "episode_level_ari": round(float(ag_ep.ari), 4),
                "frame_contingency": _contingency_to_json(ag_frame.contingency),
                "episode_contingency": _contingency_to_json(ag_ep.contingency),
            }
        )
    (analysis_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[loop] analysis summary: {json.dumps(summary, indent=2)}")
    return summary


def run_eval_all(
    cfg: ExperimentConfig,
    arms: list[str],
    device: str = "auto",
    seed_set: str = "eval",
    step: int | None = None,
) -> None:
    for arm in arms:
        for s in cfg.train.seeds:
            if not (run_dir(cfg, arm, s) / "done.json").exists():
                continue
            if eval_episodes_path(cfg, arm, s, seed_set, step=step).exists():
                continue
            print(f"[loop] evaluating {arm} seed{s} on {seed_set} seeds...", flush=True)
            eval_arm_seed(cfg, arm, s, seed_set=seed_set, device=device, step=step)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 6 experiment orchestrator.")
    ap.add_argument("--config", nargs="+", default=["configs/base.yaml"])
    ap.add_argument("--stage", default="all", choices=["all", *STAGES])
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    ap.add_argument("--selection-seed", type=int, default=0)
    ap.add_argument("--step", type=int, default=None, help="intermediate checkpoint step (e.g. 100000)")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--interleave", action="store_true", default=True)
    ap.add_argument("--no-interleave", dest="interleave", action="store_false")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    cfg = load_config(*args.config)
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    for st in stages:
        print(f"=== STAGE: {st} ===", flush=True)
        if st == "split":
            get_split(cfg)
        elif st == "train_baseline":
            jobs = build_train_jobs(["baseline"], list(cfg.train.seeds), interleave=False)
            run_training_queue(
                args.config, cfg, jobs, concurrency=args.concurrency, device=args.device, stop_step=args.step
            )
        elif st == "selection_rollouts":
            run_selection_rollouts(cfg, baseline_seed=args.selection_seed, device=args.device, step=args.step)
        elif st == "analyze":
            run_analysis(cfg, baseline_seed=args.selection_seed)
        elif st == "select":
            run_selections(cfg, run_id=make_run_id("baseline", args.selection_seed), seed_set="selection")
        elif st == "train_arms":
            non_base = [a for a in args.arms if a != "baseline"]
            jobs = build_train_jobs(non_base, list(cfg.train.seeds), interleave=args.interleave)
            run_training_queue(
                args.config, cfg, jobs, concurrency=args.concurrency, device=args.device, stop_step=args.step
            )
        elif st == "eval_all":
            run_eval_all(cfg, list(args.arms), device=args.device, step=args.step)
        elif st == "report":
            summarize_experiment(cfg, arms=tuple(args.arms), step=args.step)
    return 0


if __name__ == "__main__":
    sys.exit(main())
