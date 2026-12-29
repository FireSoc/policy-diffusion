"""Aggregate eval results across arms and seeds into Phase 7 tables (JSON + CSV + Markdown)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from dengine.analysis.heuristics import classify_failures
from dengine.config import ExperimentConfig, load_config
from dengine.data.schema import make_run_id, read_episodes, read_steps, rollout_dir
from dengine.eval import pooled_bootstrap_ci, sampler_tag, seed_mean_std, wilson_ci
from dengine.train import ARMS


def paired_diff_bootstrap_ci(
    a_per_seed: list[np.ndarray],
    b_per_seed: list[np.ndarray],
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Stratified bootstrap CI for pooled_rate(a) - pooled_rate(b)."""
    rng = np.random.default_rng(seed)

    def _boot_means(per_seed: list[np.ndarray]) -> np.ndarray:
        arrays = [np.asarray(x, dtype=np.float64) for x in per_seed]
        total = sum(len(x) for x in arrays)
        acc = np.zeros(n_boot, dtype=np.float64)
        for arr in arrays:
            idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
            acc += arr[idx].sum(axis=1)
        return acc / total

    mean_a = sum(float(np.sum(x)) for x in a_per_seed) / sum(len(x) for x in a_per_seed)
    mean_b = sum(float(np.sum(x)) for x in b_per_seed) / sum(len(x) for x in b_per_seed)
    diffs = _boot_means(a_per_seed) - _boot_means(b_per_seed)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(mean_a - mean_b), float(lo), float(hi)


def eval_episodes_path(cfg: ExperimentConfig, arm: str, train_seed: int, seed_set: str = "eval") -> Path:
    tag = sampler_tag(cfg.eval.noise_scheduler, cfg.eval.inference_steps)
    return cfg.exp_dir / "eval" / arm / f"seed{train_seed}" / f"{seed_set}_{tag}" / "episodes.parquet"


def render_markdown(result: dict) -> str:
    """Render experiment summary dict into a readable Markdown report."""
    now_utc = datetime.now(UTC)
    now_cairo = now_utc.astimezone(timezone(timedelta(hours=2)))
    lines = [
        f"# Policy Diffusion Results ({result['experiment']})",
        "",
        f"- **Updated:** {now_cairo.strftime('%Y-%m-%d %H:%M UTC+2')} ({now_utc.strftime('%Y-%m-%d %H:%M UTC')})",
        f"- **Seed set:** `{result['seed_set']}` | **Sampler:** `{result['sampler']}`",
        "",
        "## Pooled Summary by Arm",
        "",
        "| Arm | Seeds | Pooled k/n | Pooled Success | 95% Bootstrap CI | Seed Mean +/- Std | Mean Max Coverage |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: |",
    ]
    arms = result.get("arms", {})
    if not arms:
        lines.append("| *(no evaluated checkpoints yet)* | | | | | | |")
    for arm, info in arms.items():
        seeds_str = ",".join(str(s) for s in info["seeds"])
        lo, hi = info["pooled_bootstrap_ci"]
        lines.append(
            f"| `{arm}` | {seeds_str} ({info['n_seeds']}) | "
            f"{info['pooled_k']}/{info['pooled_n']} | "
            f"{info['pooled_success_rate']:.1%} | "
            f"[{lo:.1%}, {hi:.1%}] | "
            f"{info['seed_mean']:.1%} +/- {info['seed_std']:.1%} | "
            f"{info['pooled_mean_max_coverage']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Per-Seed Results",
            "",
            "| Arm | Seed | k/n | Success Rate | 95% Wilson CI | Mean Max Coverage |",
            "| --- | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for arm, info in arms.items():
        for sr in info["per_seed"]:
            wlo, whi = sr["wilson_ci"]
            lines.append(
                f"| `{arm}` | {sr['train_seed']} | "
                f"{sr['n_success']}/{sr['n_episodes']} | "
                f"{sr['success_rate']:.1%} | "
                f"[{wlo:.1%}, {whi:.1%}] | "
                f"{sr['mean_max_coverage']:.3f} |"
            )

    comparisons = result.get("comparisons", {})
    if comparisons:
        lines.extend(
            [
                "",
                "## Pairwise Comparisons (Stratified Bootstrap)",
                "",
                "| Comparison | Diff (pp) | 95% Bootstrap CI (pp) | Significant (95%) |",
                "| --- | ---: | --- | --- |",
            ]
        )
        for name, cmp in comparisons.items():
            clo, chi = cmp["bootstrap_ci"]
            sig = "Yes" if cmp["significant_95"] else "No"
            lines.append(
                f"| `{name}` | {cmp['diff'] * 100:+.2f} | " f"[{clo * 100:+.2f}, {chi * 100:+.2f}] | {sig} |"
            )

    pft = result.get("per_failure_type", {})
    if pft:
        arm_names = list(arms.keys())
        header = "| Failure Type | N eval seeds | " + " | ".join(f"`{a}`" for a in arm_names) + " |"
        sep = "| --- | ---: | " + " | ".join("---:" for _ in arm_names) + " |"
        lines.extend(["", "## Success Rate by Baseline-s0 Failure Type", "", header, sep])
        for ftype, row in pft.items():
            cells = []
            for a in arm_names:
                ar = row["by_arm"].get(a)
                cells.append(
                    f"{ar['pooled_success_rate']:.1%} ({ar['pooled_k']}/{ar['pooled_n']})" if ar else "-"
                )
            lines.append(f"| `{ftype}` | {row['n_eval_seeds']} | " + " | ".join(cells) + " |")

    lines.append("")
    return "\n".join(lines)


def summarize_experiment(cfg: ExperimentConfig, arms: tuple[str, ...] = ARMS, seed_set: str = "eval") -> dict:
    """Summarize all available evaluated (arm, seed) checkpoints."""
    tag = sampler_tag(cfg.eval.noise_scheduler, cfg.eval.inference_steps)
    arms_out: dict[str, dict] = {}
    arm_seed_dfs: dict[str, dict[int, pd.DataFrame]] = {}
    for arm in arms:
        per_seed, succ_arrays, cov_arrays = [], [], []
        arm_seed_dfs[arm] = {}
        for s in cfg.train.seeds:
            p = eval_episodes_path(cfg, arm, s, seed_set=seed_set)
            if not p.exists():
                continue
            df = pd.read_parquet(p)
            arm_seed_dfs[arm][s] = df
            succ = df["success"].to_numpy(dtype=bool)
            cov = df["max_coverage"].to_numpy(dtype=np.float64)
            k, n = int(succ.sum()), int(len(succ))
            lo, hi = wilson_ci(k, n)
            per_seed.append(
                {
                    "train_seed": int(s),
                    "n_episodes": n,
                    "n_success": k,
                    "success_rate": round(k / n, 6),
                    "wilson_ci": [round(lo, 6), round(hi, 6)],
                    "mean_max_coverage": round(float(cov.mean()), 6),
                }
            )
            succ_arrays.append(succ)
            cov_arrays.append(cov)
        if not per_seed:
            continue
        rates = [r["success_rate"] for r in per_seed]
        mean_r, std_r = seed_mean_std(rates)
        pooled_succ = np.concatenate(succ_arrays)
        pooled_cov = np.concatenate(cov_arrays)
        boot_lo, boot_hi = pooled_bootstrap_ci(succ_arrays, n_boot=cfg.eval.bootstrap_samples, seed=cfg.seed)
        arms_out[arm] = {
            "n_seeds": len(per_seed),
            "seeds": [r["train_seed"] for r in per_seed],
            "per_seed": per_seed,
            "seed_mean": round(float(mean_r), 6),
            "seed_std": round(float(std_r), 6),
            "pooled_n": int(len(pooled_succ)),
            "pooled_k": int(pooled_succ.sum()),
            "pooled_success_rate": round(float(pooled_succ.mean()), 6),
            "pooled_bootstrap_ci": [round(float(boot_lo), 6), round(float(boot_hi), 6)],
            "pooled_mean_max_coverage": round(float(pooled_cov.mean()), 6),
            "seed_mean_max_coverage": round(float(np.mean([r["mean_max_coverage"] for r in per_seed])), 6),
        }
    comparisons: dict[str, dict] = {}
    for ref in ("baseline", "random"):
        if ref not in arms_out:
            continue
        ref_arrays = [arm_seed_dfs[ref][s]["success"].to_numpy(dtype=bool) for s in arms_out[ref]["seeds"]]
        for arm in arms_out:
            if arm == ref:
                continue
            arm_arrays = [
                arm_seed_dfs[arm][s]["success"].to_numpy(dtype=bool) for s in arms_out[arm]["seeds"]
            ]
            diff, lo, hi = paired_diff_bootstrap_ci(
                arm_arrays, ref_arrays, n_boot=cfg.eval.bootstrap_samples, seed=cfg.seed
            )
            comparisons[f"{arm}_minus_{ref}"] = {
                "diff": round(diff, 6),
                "bootstrap_ci": [round(lo, 6), round(hi, 6)],
                "significant_95": bool(lo > 0 or hi < 0),
            }
    per_failure_type: dict[str, dict] = {}
    base_eval_rdir = rollout_dir(cfg.exp_dir, make_run_id("baseline", cfg.train.seeds[0]), seed_set)
    if (base_eval_rdir / "episodes.parquet").exists() and (base_eval_rdir / "steps.parquet").exists():
        ep_df = read_episodes(base_eval_rdir / "episodes.parquet")
        st_df = read_steps(base_eval_rdir / "steps.parquet")
        typed = classify_failures(ep_df, st_df, cfg.heuristics).copy()
        ep_seed_map = ep_df.set_index("episode_id")["env_seed"].to_dict()
        typed["env_seed"] = typed.index.map(ep_seed_map)
        type_to_seeds = {
            str(ftype): sorted(int(x) for x in grp["env_seed"].tolist())
            for ftype, grp in typed.groupby("primary")
        }
        type_to_seeds["baseline_s0_succeeded"] = sorted(
            int(x) for x in ep_df[ep_df["success"]]["env_seed"].tolist()
        )
        for ftype, seeds_list in type_to_seeds.items():
            seed_set_ids = set(seeds_list)
            row = {"n_eval_seeds": len(seeds_list), "by_arm": {}}
            for arm in arms_out:
                vals = []
                for s in arms_out[arm]["seeds"]:
                    sub = arm_seed_dfs[arm][s]
                    sub = sub[sub["env_seed"].isin(seed_set_ids)]
                    vals.append(sub["success"].to_numpy(dtype=bool))
                if vals:
                    pooled = np.concatenate(vals)
                    if len(pooled) > 0:
                        row["by_arm"][arm] = {
                            "pooled_success_rate": round(float(pooled.mean()), 6),
                            "pooled_k": int(pooled.sum()),
                            "pooled_n": int(len(pooled)),
                        }
            per_failure_type[ftype] = row
    result = {
        "experiment": cfg.name,
        "seed_set": seed_set,
        "sampler": tag,
        "arms": arms_out,
        "comparisons": comparisons,
        "per_failure_type": per_failure_type,
    }
    out_dir = cfg.exp_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results_summary.json").write_text(json.dumps(result, indent=2))
    (out_dir / "results.md").write_text(render_markdown(result))
    rows = []
    for arm, info in arms_out.items():
        for sr in info["per_seed"]:
            rows.append(
                {
                    "arm": arm,
                    "scope": f"seed{sr['train_seed']}",
                    "n_episodes": sr["n_episodes"],
                    "n_success": sr["n_success"],
                    "success_rate": sr["success_rate"],
                    "ci_low": sr["wilson_ci"][0],
                    "ci_high": sr["wilson_ci"][1],
                    "seed_std": None,
                    "mean_max_coverage": sr["mean_max_coverage"],
                }
            )
        rows.append(
            {
                "arm": arm,
                "scope": "pooled",
                "n_episodes": info["pooled_n"],
                "n_success": info["pooled_k"],
                "success_rate": info["pooled_success_rate"],
                "ci_low": info["pooled_bootstrap_ci"][0],
                "ci_high": info["pooled_bootstrap_ci"][1],
                "seed_std": info["seed_std"],
                "mean_max_coverage": info["pooled_mean_max_coverage"],
            }
        )
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "results_table.csv", index=False)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Summarize eval results across arms and seeds.")
    ap.add_argument("--config", nargs="+", default=["configs/base.yaml"])
    ap.add_argument("--seed-set", default="eval", choices=["eval", "selection", "dev"])
    args = ap.parse_args(argv)
    cfg = load_config(*args.config)
    res = summarize_experiment(cfg, seed_set=args.seed_set)
    print(json.dumps(res["arms"], indent=2))
    print(json.dumps(res["comparisons"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
