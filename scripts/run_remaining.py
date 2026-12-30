#!/usr/bin/env python3
"""Autonomous experiment driver for the 100k-step Policy Diffusion experiment.

Designed to run unsupervised inside tmux session `driver`, logging to ~/driver.log.
Every step is idempotent and skips completed work so it can be re-run safely after a crash.

Plan (updated 2026-12-30 after billing outage):
- Keep the pinned 200k-step PushT recipe/LR schedule, stopping cleanly at step 100,000.
- Reuse baseline s0 & s1 100k checkpoints (and random s0's 50k checkpoint, resuming to 100k).
- Archive old 200k-driven selection artifacts to runs/base/archive_200k/ for reference.
- Redo selection rollouts, analysis, and selectors from baseline s0's 100k checkpoint.
- Run one training job at a time (MAX_CONCURRENT_TRAINS = 1) in priority order, evaluating
  each 100k checkpoint immediately and regenerating docs/results.md after every eval.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from dengine.analysis.report import eval_episodes_path
from dengine.config import load_config
from dengine.data.schema import make_run_id, rollout_dir
from dengine.train import is_step_checkpoint_complete, run_dir

REPO_DIR = Path(__file__).resolve().parent.parent
CONFIGS = ["configs/base.yaml"]
DEVICE = "cuda"
TARGET_STEP = 100000
DOCS_RESULTS = REPO_DIR / "docs" / "results.md"

# Priority queue of training runs (one at a time).
TRAIN_QUEUE: list[tuple[str, int]] = [
    ("random", 0),
    ("random", 1),
    ("targeted_clip", 0),
    ("targeted_clip", 1),
    ("baseline", 2),
    ("targeted_state", 0),
    ("random", 2),
    ("targeted_clip", 2),
    ("targeted_state", 1),
    ("targeted_state", 2),
]

ALL_EVAL_TARGETS: list[tuple[str, int]] = [
    ("baseline", 0),
    ("baseline", 1),
    *TRAIN_QUEUE,
]


def now_str() -> str:
    utc = datetime.now(UTC)
    pst = utc.astimezone(timezone(timedelta(hours=-8)))
    return f"{pst.strftime('%Y-%m-%d %H:%M:%S PST')} ({utc.strftime('%H:%M:%S UTC')})"


def log(msg: str) -> None:
    print(f"[{now_str()}] {msg}", flush=True)


def run_cmd(cmd: list[str], *, log_file: Path | None = None, label: str = "") -> int:
    """Run a command synchronously; return its exit code without raising."""
    log(f"RUN ({label}): {' '.join(cmd)}")
    t0 = time.monotonic()
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a") as lf:
            lf.write(f"\n=== {now_str()} | {' '.join(cmd)} ===\n")
            lf.flush()
            proc = subprocess.run(cmd, cwd=REPO_DIR, stdout=lf, stderr=subprocess.STDOUT)
        rc = proc.returncode
    else:
        proc = subprocess.run(cmd, cwd=REPO_DIR)
        rc = proc.returncode
    dt = time.monotonic() - t0
    log(f"END ({label}): exit={rc} elapsed={dt:.1f}s")
    return rc


def tail_file(path: Path, n: int = 25) -> str:
    if not path.exists():
        return "(log file not found)"
    try:
        raw = path.read_text(errors="replace").replace("\r", "\n")
        return "\n".join(raw.splitlines()[-n:])
    except Exception as exc:
        return f"(failed to read log: {exc})"


def is_train_done(cfg, arm: str, seed: int) -> bool:
    return is_step_checkpoint_complete(run_dir(cfg, arm, seed), TARGET_STEP)


def is_eval_done(cfg, arm: str, seed: int) -> bool:
    return eval_episodes_path(cfg, arm, seed, "eval", step=TARGET_STEP).exists()


def save_status(status_path: Path, state: dict) -> None:
    state["updated_at"] = now_str()
    status_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(status_path)


def archive_200k_selection_artifacts(cfg) -> None:
    """Move 200k-driven selection/analysis/rollout artifacts into runs/base/archive_200k/ once.

    Preserves pool.npz and demo_states__*.parquet (which do not depend on the baseline checkpoint).
    """
    archive_dir = cfg.exp_dir / "archive_200k"
    marker = archive_dir / "ARCHIVED_FROM_200K.txt"
    if marker.exists():
        log(f"200k selection archive already present at {archive_dir}; skipping archive step.")
        return

    archive_dir.mkdir(parents=True, exist_ok=True)
    for name in ("rollouts", "frames", "selections"):
        src = cfg.exp_dir / name
        dst = archive_dir / name
        if src.exists() and not dst.exists():
            shutil.move(str(src), str(dst))
            log(f"Archived {src} -> {dst}")

    emb_rollouts = cfg.exp_dir / "embeddings" / "open_clip__ViT-B-32__openai" / "rollouts.npz"
    if emb_rollouts.exists():
        dst = archive_dir / "rollouts_embeddings.npz"
        shutil.move(str(emb_rollouts), str(dst))
        log(f"Archived {emb_rollouts} -> {dst} (kept pool.npz)")

    analysis_src = cfg.exp_dir / "analysis"
    analysis_dst = archive_dir / "analysis"
    if analysis_src.exists():
        analysis_dst.mkdir(parents=True, exist_ok=True)
        for item in analysis_src.iterdir():
            if item.name.startswith("demo_states__"):
                continue  # dataset-only cache, keep in place
            shutil.move(str(item), str(analysis_dst / item.name))
            log(f"Archived {item} -> {analysis_dst / item.name}")

    marker.write_text(
        f"Archived 200k-driven selection artifacts on {now_str()} before re-running selection on baseline s0 step 100000.\n"
    )
    log(f"Wrote archive marker {marker}")


def run_report(log_dir: Path) -> None:
    rc = run_cmd(
        [
            sys.executable,
            "-m",
            "dengine.analysis.report",
            "--config",
            *CONFIGS,
            "--seed-set",
            "eval",
            "--step",
            str(TARGET_STEP),
            "--docs-out",
            str(DOCS_RESULTS),
        ],
        log_file=log_dir / "report.log",
        label="report",
    )
    if rc != 0:
        log(f"WARNING: report aggregator exited with {rc}")


def run_eval_if_needed(cfg, arm: str, seed: int, log_dir: Path, state: dict, status_path: Path) -> bool:
    key = f"{arm}_s{seed}"
    if is_eval_done(cfg, arm, seed):
        if key not in state["evals_completed"]:
            state["evals_completed"].append(key)
        return True
    if key in state["evals_failed"]:
        return False
    eval_log = log_dir / f"eval_{arm}_s{seed}_100k.log"
    state["current_eval"] = key
    save_status(status_path, state)
    rc = run_cmd(
        [
            sys.executable,
            "-m",
            "dengine.eval",
            "--config",
            *CONFIGS,
            "--arm",
            arm,
            "--train-seed",
            str(seed),
            "--seed-set",
            "eval",
            "--step",
            str(TARGET_STEP),
            "--device",
            DEVICE,
        ],
        log_file=eval_log,
        label=f"eval {key} @ {TARGET_STEP}",
    )
    state["current_eval"] = None
    if rc == 0 and is_eval_done(cfg, arm, seed):
        if key not in state["evals_completed"]:
            state["evals_completed"].append(key)
        run_report(log_dir)
        save_status(status_path, state)
        return True
    log(f"ERROR: eval failed for {key} (exit={rc}). Tail:\n{tail_file(eval_log)}")
    state["evals_failed"][key] = {"exit_code": rc, "at": now_str()}
    save_status(status_path, state)
    return False


def main() -> int:
    os.environ["PATH"] = f"{Path.home() / '.local' / 'bin'}:{os.environ.get('PATH', '')}"
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.chdir(REPO_DIR)

    cfg = load_config(*CONFIGS)
    log_dir = cfg.exp_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    status_path = cfg.exp_dir / "driver_status.json"

    state: dict = {
        "stage": "init",
        "target_step": TARGET_STEP,
        "schedule_steps": cfg.train.steps,
        "started_at": now_str(),
        "current_train": None,
        "current_eval": None,
        "trains_completed": [],
        "trains_failed": {},
        "evals_completed": [],
        "evals_failed": {},
        "selection_done": False,
        "random_selection_unchanged": None,
        "pending_trains": [],
    }
    for arm, seed in ALL_EVAL_TARGETS:
        if is_train_done(cfg, arm, seed):
            state["trains_completed"].append(f"{arm}_s{seed}")
        if is_eval_done(cfg, arm, seed):
            state["evals_completed"].append(f"{arm}_s{seed}")
    state["pending_trains"] = [f"{a}_s{s}" for a, s in TRAIN_QUEUE if not is_train_done(cfg, a, s)]
    save_status(status_path, state)
    log(
        f"=== Policy Diffusion Autonomous Driver Started (target_step={TARGET_STEP}, schedule={cfg.train.steps}) ==="
    )

    # ------------------------------------------------------------------
    # STEP 0: Archive 200k-driven selection artifacts for reference
    # ------------------------------------------------------------------
    state["stage"] = "archive_200k"
    save_status(status_path, state)
    archive_200k_selection_artifacts(cfg)

    # ------------------------------------------------------------------
    # STEP 1: Evaluate baseline s0 and s1 at their 100k checkpoints
    # ------------------------------------------------------------------
    state["stage"] = "eval_baseline_100k"
    save_status(status_path, state)
    for bseed in (0, 1):
        if not is_train_done(cfg, "baseline", bseed):
            log(f"FATAL: baseline seed {bseed} missing complete checkpoint {TARGET_STEP:06d}")
            state["stage"] = f"missing_baseline_s{bseed}_100k"
            save_status(status_path, state)
            return 1
        run_eval_if_needed(cfg, "baseline", bseed, log_dir, state, status_path)
    run_report(log_dir)

    # ------------------------------------------------------------------
    # STEP 2: Redo selection rollouts, analysis, and selectors on baseline s0 @ 100k
    # ------------------------------------------------------------------
    state["stage"] = "selection_rollouts_100k"
    save_status(status_path, state)
    run_id = make_run_id("baseline", 0)
    sel_rdir = rollout_dir(cfg.exp_dir, run_id, "selection")
    if (sel_rdir / "episodes.parquet").exists() and (sel_rdir / "steps.parquet").exists():
        log(f"100k selection rollouts already present at {sel_rdir}; skipping.")
    else:
        rc = run_cmd(
            [
                sys.executable,
                "-m",
                "dengine.loop",
                "--config",
                *CONFIGS,
                "--stage",
                "selection_rollouts",
                "--selection-seed",
                "0",
                "--step",
                str(TARGET_STEP),
                "--device",
                DEVICE,
            ],
            log_file=log_dir / "selection_rollouts_100k.log",
            label="selection_rollouts @ 100k",
        )
        if rc != 0:
            log(
                f"FATAL: selection_rollouts failed (exit={rc}). Tail:\n"
                f"{tail_file(log_dir / 'selection_rollouts_100k.log')}"
            )
            state["stage"] = "failed_selection_rollouts"
            save_status(status_path, state)
            return 1

    state["stage"] = "analyze_100k"
    save_status(status_path, state)
    analysis_summary = cfg.exp_dir / "analysis" / "analysis_summary.json"
    clusters_pq = cfg.exp_dir / "analysis" / "failure_clusters.parquet"
    if analysis_summary.exists() and clusters_pq.exists():
        log("100k analysis artifacts already exist; skipping.")
    else:
        rc = run_cmd(
            [
                sys.executable,
                "-m",
                "dengine.loop",
                "--config",
                *CONFIGS,
                "--stage",
                "analyze",
                "--selection-seed",
                "0",
            ],
            log_file=log_dir / "analyze_100k.log",
            label="analyze @ 100k",
        )
        if rc != 0:
            log(f"FATAL: analyze failed (exit={rc}). Tail:\n{tail_file(log_dir / 'analyze_100k.log')}")
            state["stage"] = "failed_analyze"
            save_status(status_path, state)
            return 1

    state["stage"] = "select_100k"
    save_status(status_path, state)
    sel_dir = cfg.exp_dir / "selections"
    required_sel = [
        sel_dir / f"{name}.json" for name in ("random", "targeted_clip", "targeted_state", "summary")
    ]
    if all(p.exists() for p in required_sel):
        log("100k selection JSONs already exist; skipping selector step.")
    else:
        rc = run_cmd(
            [
                sys.executable,
                "-m",
                "dengine.select.run",
                "--config",
                *CONFIGS,
                "--run-id",
                run_id,
                "--seed-set",
                "selection",
            ],
            log_file=log_dir / "select_100k.log",
            label="select @ 100k",
        )
        if rc != 0:
            log(f"FATAL: selection failed (exit={rc}). Tail:\n{tail_file(log_dir / 'select_100k.log')}")
            state["stage"] = "failed_select"
            save_status(status_path, state)
            return 1

    # Verify random selection is unchanged vs 200k archive (so random s0 can safely resume from 50k)
    old_rand = cfg.exp_dir / "archive_200k" / "selections" / "random.json"
    new_rand = sel_dir / "random.json"
    if old_rand.exists() and new_rand.exists():
        old_ids = json.loads(old_rand.read_text())["episode_ids"]
        new_ids = json.loads(new_rand.read_text())["episode_ids"]
        same = old_ids == new_ids
        state["random_selection_unchanged"] = same
        log(f"Random selection identical to 200k archive: {same}")
        if not same:
            log("FATAL: random selection changed unexpectedly; cannot resume random_s0 from 50k!")
            state["stage"] = "failed_random_mismatch"
            save_status(status_path, state)
            return 1

    state["selection_done"] = True
    log(f"100k Selection summary:\n{(sel_dir / 'summary.json').read_text()}")
    save_status(status_path, state)

    # ------------------------------------------------------------------
    # STEP 3: Sequential training (1 at a time) + immediate 100k eval
    # ------------------------------------------------------------------
    state["stage"] = "train_and_eval_queue"
    save_status(status_path, state)

    for idx, (arm, seed) in enumerate(TRAIN_QUEUE):
        key = f"{arm}_s{seed}"
        state["pending_trains"] = [f"{a}_s{s}" for a, s in TRAIN_QUEUE[idx:] if not is_train_done(cfg, a, s)]
        save_status(status_path, state)

        if not is_train_done(cfg, arm, seed):
            state["current_train"] = key
            save_status(status_path, state)
            lpath = log_dir / f"train_{arm}_s{seed}_100k.log"
            rc = run_cmd(
                [
                    sys.executable,
                    "-m",
                    "dengine.train",
                    "--config",
                    *CONFIGS,
                    "--arm",
                    arm,
                    "--train-seed",
                    str(seed),
                    "--device",
                    DEVICE,
                    "--stop-step",
                    str(TARGET_STEP),
                ],
                log_file=lpath,
                label=f"train {key} -> {TARGET_STEP}",
            )
            state["current_train"] = None
            if rc == 0 and is_train_done(cfg, arm, seed):
                log(f"TRAIN DONE: {key} @ {TARGET_STEP}")
                if key not in state["trains_completed"]:
                    state["trains_completed"].append(key)
            else:
                log(f"TRAIN FAILED: {key} (exit={rc}). Tail:\n{tail_file(lpath)}")
                state["trains_failed"][key] = {"exit_code": rc, "at": now_str()}
                save_status(status_path, state)
                continue
        else:
            if key not in state["trains_completed"]:
                state["trains_completed"].append(key)

        run_eval_if_needed(cfg, arm, seed, log_dir, state, status_path)

    state["pending_trains"] = []

    # ------------------------------------------------------------------
    # STEP 4: Final report pass
    # ------------------------------------------------------------------
    state["stage"] = "final_report"
    save_status(status_path, state)
    run_report(log_dir)
    state["stage"] = "completed"
    save_status(status_path, state)
    log(
        f"=== Driver Finished === completed_trains={state['trains_completed']} "
        f"failed_trains={list(state['trains_failed'].keys())} "
        f"completed_evals={state['evals_completed']} "
        f"failed_evals={list(state['evals_failed'].keys())}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
