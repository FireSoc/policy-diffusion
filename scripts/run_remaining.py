#!/usr/bin/env python3
"""Autonomous experiment driver for the remaining Policy Diffusion runs.

Designed to run unsupervised inside tmux session `driver`, logging to ~/driver.log.
Every step is idempotent and skips completed work so it can be re-run safely after a crash.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from dengine.analysis.report import eval_episodes_path
from dengine.config import load_config
from dengine.data.schema import make_run_id, rollout_dir
from dengine.train import run_dir

REPO_DIR = Path(__file__).resolve().parent.parent
CONFIGS = ["configs/base.yaml"]
DEVICE = "cuda"
MAX_CONCURRENT_TRAINS = 2
POLL_INTERVAL_S = 15

# Priority queue of remaining training runs (baseline seed0 & seed1 are already running externally).
TRAIN_QUEUE: list[tuple[str, int]] = [
    ("random", 0),
    ("targeted_clip", 0),
    ("random", 1),
    ("targeted_clip", 1),
    ("targeted_state", 0),
    ("baseline", 2),
    ("targeted_state", 1),
    ("random", 2),
    ("targeted_clip", 2),
    ("targeted_state", 2),
]

ALL_EVAL_TARGETS: list[tuple[str, int]] = [
    ("baseline", 0),
    ("baseline", 1),
    *TRAIN_QUEUE,
]

_OUTPUT_DIR_RE = re.compile(r"--output_dir=(\S+)")


def now_str() -> str:
    utc = datetime.now(UTC)
    cairo = utc.astimezone(timezone(timedelta(hours=2)))
    return f"{cairo.strftime('%Y-%m-%d %H:%M:%S UTC+2')} ({utc.strftime('%H:%M:%S UTC')})"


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


def running_lerobot_output_dirs() -> set[str]:
    """Return --output_dir values for all currently running lerobot-train processes."""
    out = subprocess.run(
        ["ps", "-eo", "args"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    dirs: set[str] = set()
    for line in out.splitlines():
        if "lerobot-train" not in line:
            continue
        m = _OUTPUT_DIR_RE.search(line)
        if m:
            dirs.add(m.group(1).rstrip("/"))
    return dirs


def train_rel_dir(cfg, arm: str, seed: int) -> str:
    return str(run_dir(cfg, arm, seed)).rstrip("/")


def is_train_done(cfg, arm: str, seed: int) -> bool:
    return (run_dir(cfg, arm, seed) / "done.json").exists()


def is_eval_done(cfg, arm: str, seed: int) -> bool:
    return eval_episodes_path(cfg, arm, seed, "eval").exists()


def dataset_ready(cfg, arm: str) -> bool:
    if arm == "baseline":
        return (cfg.exp_dir / "datasets" / "baseline" / "meta" / "info.json").exists()
    return (cfg.exp_dir / "datasets" / arm / "meta" / "info.json").exists()


def save_status(status_path: Path, state: dict) -> None:
    state["updated_at"] = now_str()
    status_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(status_path)


def run_report(log_dir: Path) -> None:
    rc = run_cmd(
        [sys.executable, "-m", "dengine.analysis.report", "--config", *CONFIGS, "--seed-set", "eval"],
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
    eval_log = log_dir / f"eval_{arm}_s{seed}.log"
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
            "--device",
            DEVICE,
        ],
        log_file=eval_log,
        label=f"eval {key}",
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
        "started_at": now_str(),
        "active_trains": [],
        "external_trains": [],
        "trains_completed": [],
        "trains_failed": {},
        "evals_completed": [],
        "evals_failed": {},
        "current_eval": None,
        "selection_done": False,
    }
    save_status(status_path, state)
    log("=== Policy Diffusion Autonomous Driver Started ===")

    # ------------------------------------------------------------------
    # STEP 1: Wait for baseline seed 0, then evaluate it on 300 eval seeds
    # ------------------------------------------------------------------
    state["stage"] = "wait_baseline_s0"
    save_status(status_path, state)
    b0_dir = train_rel_dir(cfg, "baseline", 0)
    last_hb = 0.0
    while True:
        running = running_lerobot_output_dirs()
        b0_running = any(d.endswith("train/baseline/seed0") for d in running)
        if is_train_done(cfg, "baseline", 0) and not b0_running:
            log("Baseline seed 0 training is complete (done.json present).")
            break
        if not b0_running and not is_train_done(cfg, "baseline", 0):
            log(
                "WARNING: baseline seed 0 is not running and done.json is missing; resuming via dengine.train..."
            )
            rc = run_cmd(
                [
                    sys.executable,
                    "-m",
                    "dengine.train",
                    "--config",
                    *CONFIGS,
                    "--arm",
                    "baseline",
                    "--train-seed",
                    "0",
                    "--device",
                    DEVICE,
                ],
                log_file=log_dir / "train_baseline_s0_resume.log",
                label="resume baseline_s0",
            )
            if rc != 0 or not is_train_done(cfg, "baseline", 0):
                log(f"FATAL: baseline seed 0 failed to complete (exit={rc}). Cannot run selection.")
                state["stage"] = "failed_baseline_s0"
                save_status(status_path, state)
                return 1
            break
        now_t = time.monotonic()
        if now_t - last_hb >= 120:
            log(f"Waiting for baseline seed 0 ({b0_dir})... active lerobot-train dirs: {sorted(running)}")
            last_hb = now_t
        time.sleep(20)

    state["stage"] = "eval_baseline_s0"
    save_status(status_path, state)
    run_eval_if_needed(cfg, "baseline", 0, log_dir, state, status_path)

    # ------------------------------------------------------------------
    # STEP 2: Selection rollouts (200 seeds) + Analysis (ingest, embed, cluster, heuristics, agreement)
    # ------------------------------------------------------------------
    state["stage"] = "selection_rollouts"
    save_status(status_path, state)
    run_id = make_run_id("baseline", 0)
    sel_rdir = rollout_dir(cfg.exp_dir, run_id, "selection")
    if (sel_rdir / "episodes.parquet").exists() and (sel_rdir / "steps.parquet").exists():
        log(f"Selection rollouts already present at {sel_rdir}; skipping.")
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
                "--device",
                DEVICE,
            ],
            log_file=log_dir / "selection_rollouts.log",
            label="selection_rollouts",
        )
        if rc != 0:
            log(
                f"FATAL: selection_rollouts failed (exit={rc}). Tail:\n{tail_file(log_dir / 'selection_rollouts.log')}"
            )
            state["stage"] = "failed_selection_rollouts"
            save_status(status_path, state)
            return 1

    state["stage"] = "analyze"
    save_status(status_path, state)
    analysis_summary = cfg.exp_dir / "analysis" / "analysis_summary.json"
    clusters_pq = cfg.exp_dir / "analysis" / "failure_clusters.parquet"
    if analysis_summary.exists() and clusters_pq.exists():
        log("Analysis artifacts (failure_clusters.parquet + analysis_summary.json) already exist; skipping.")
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
            log_file=log_dir / "analyze.log",
            label="analyze",
        )
        if rc != 0:
            log(f"FATAL: analyze failed (exit={rc}). Tail:\n{tail_file(log_dir / 'analyze.log')}")
            state["stage"] = "failed_analyze"
            save_status(status_path, state)
            return 1

    # ------------------------------------------------------------------
    # STEP 3: Selectors (random, targeted_clip, targeted_state) with B=25
    # ------------------------------------------------------------------
    state["stage"] = "select"
    save_status(status_path, state)
    sel_dir = cfg.exp_dir / "selections"
    required_sel = [
        sel_dir / f"{name}.json" for name in ("random", "targeted_clip", "targeted_state", "summary")
    ]
    if all(p.exists() for p in required_sel):
        log("All selection JSONs already exist; skipping selector step.")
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
            log_file=log_dir / "select.log",
            label="select",
        )
        if rc != 0:
            log(f"FATAL: selection failed (exit={rc}). Tail:\n{tail_file(log_dir / 'select.log')}")
            state["stage"] = "failed_select"
            save_status(status_path, state)
            return 1
    state["selection_done"] = True
    log(f"Selection summary:\n{(sel_dir / 'summary.json').read_text()}")
    save_status(status_path, state)

    # ------------------------------------------------------------------
    # STEP 4: Managed GPU Training + Eval Scheduler (max 2 concurrent trainings)
    # ------------------------------------------------------------------
    state["stage"] = "train_and_eval_queue"
    pending: list[tuple[str, int]] = [
        (arm, seed) for arm, seed in TRAIN_QUEUE if not is_train_done(cfg, arm, seed)
    ]
    for arm, seed in ALL_EVAL_TARGETS:
        if is_train_done(cfg, arm, seed):
            key = f"{arm}_s{seed}"
            if key not in state["trains_completed"]:
                state["trains_completed"].append(key)

    active: list[tuple[str, int, subprocess.Popen, object, Path]] = []
    last_hb = 0.0

    while True:
        # 4a. Reap finished own training processes
        still_active = []
        for arm, seed, proc, lf, lpath in active:
            rc = proc.poll()
            if rc is None:
                still_active.append((arm, seed, proc, lf, lpath))
            else:
                lf.close()
                key = f"{arm}_s{seed}"
                if rc == 0 and is_train_done(cfg, arm, seed):
                    log(f"TRAIN DONE: {key} (exit=0)")
                    if key not in state["trains_completed"]:
                        state["trains_completed"].append(key)
                else:
                    log(f"TRAIN FAILED: {key} (exit={rc}). Tail:\n{tail_file(lpath)}")
                    state["trains_failed"][key] = {"exit_code": rc, "at": now_str()}
        active = still_active

        # 4b. Identify external lerobot-train processes (e.g. baseline seed 1 in its own tmux)
        running_dirs = running_lerobot_output_dirs()
        own_suffixes = {f"train/{arm}/seed{seed}" for arm, seed, _, _, _ in active}
        external_dirs = sorted(d for d in running_dirs if not any(d.endswith(sfx) for sfx in own_suffixes))

        # 4c. Evaluate any completed training that hasn't been evaluated yet
        for arm, seed in ALL_EVAL_TARGETS:
            sfx = f"train/{arm}/seed{seed}"
            is_running = any(d.endswith(sfx) for d in running_dirs)
            if is_train_done(cfg, arm, seed) and not is_running and not is_eval_done(cfg, arm, seed):
                key = f"{arm}_s{seed}"
                if key not in state["trains_completed"]:
                    state["trains_completed"].append(key)
                if key not in state["evals_failed"]:
                    run_eval_if_needed(cfg, arm, seed, log_dir, state, status_path)

        # 4d. Launch new training jobs up to MAX_CONCURRENT_TRAINS (including external ones)
        running_dirs = running_lerobot_output_dirs()
        own_suffixes = {f"train/{arm}/seed{seed}" for arm, seed, _, _, _ in active}
        external_dirs = sorted(d for d in running_dirs if not any(d.endswith(sfx) for sfx in own_suffixes))
        total_active = len(active) + len(external_dirs)

        while pending and total_active < MAX_CONCURRENT_TRAINS:
            launched_idx = None
            active_arms = {a for a, _, _, _, _ in active}
            for idx, (arm, seed) in enumerate(pending):
                if is_train_done(cfg, arm, seed):
                    launched_idx = idx
                    break
                sfx = f"train/{arm}/seed{seed}"
                if any(d.endswith(sfx) for d in running_dirs):
                    # Already running externally
                    continue
                if arm in active_arms and not dataset_ready(cfg, arm):
                    # Avoid two seeds of the same arm racing to build the LeRobot subset
                    continue
                lpath = log_dir / f"train_{arm}_s{seed}.log"
                lf = open(lpath, "a")
                cmd = [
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
                ]
                lf.write(f"\n=== {now_str()} | {' '.join(cmd)} ===\n")
                lf.flush()
                log(
                    f"LAUNCH TRAIN: {arm}_s{seed} -> {lpath} (active={total_active + 1}/{MAX_CONCURRENT_TRAINS})"
                )
                proc = subprocess.Popen(cmd, cwd=REPO_DIR, stdout=lf, stderr=subprocess.STDOUT)
                active.append((arm, seed, proc, lf, lpath))
                total_active += 1
                launched_idx = idx
                break
            if launched_idx is None:
                break
            pending.pop(launched_idx)

        state["active_trains"] = [f"{a}_s{s}" for a, s, _, _, _ in active]
        state["external_trains"] = external_dirs
        state["pending_trains"] = [f"{a}_s{s}" for a, s in pending]
        save_status(status_path, state)

        # Exit condition: nothing pending, nothing active, no external baseline_s1 still running
        b1_running = any(d.endswith("train/baseline/seed1") for d in external_dirs)
        if not pending and not active and not b1_running:
            break

        now_t = time.monotonic()
        if now_t - last_hb >= 300:
            log(
                f"HEARTBEAT: active={state['active_trains']} external={external_dirs} "
                f"pending={len(pending)} evals_done={len(state['evals_completed'])}"
            )
            last_hb = now_t
        time.sleep(POLL_INTERVAL_S)

    # ------------------------------------------------------------------
    # STEP 5: Final report pass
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
