import json
from dataclasses import replace

import numpy as np
import pandas as pd

from dengine.analysis.agreement import cluster_type_agreement
from dengine.analysis.report import (
    eval_episodes_path,
    paired_diff_bootstrap_ci,
    render_markdown,
    summarize_experiment,
)
from dengine.config import load_config
from dengine.loop import _contingency_to_json, build_train_jobs


def test_build_train_jobs_interleaved():
    jobs = build_train_jobs(["random", "targeted_clip"], [0, 1, 2], interleave=True)
    assert jobs == [
        ("random", 0),
        ("targeted_clip", 0),
        ("random", 1),
        ("targeted_clip", 1),
        ("random", 2),
        ("targeted_clip", 2),
    ]


def test_build_train_jobs_sequential():
    jobs = build_train_jobs(["random", "targeted_clip"], [0, 1], interleave=False)
    assert jobs == [("random", 0), ("random", 1), ("targeted_clip", 0), ("targeted_clip", 1)]


def test_paired_diff_bootstrap_ci_positive():
    a = [np.array([1] * 80 + [0] * 20, dtype=bool), np.array([1] * 85 + [0] * 15, dtype=bool)]
    b = [np.array([1] * 40 + [0] * 60, dtype=bool), np.array([1] * 45 + [0] * 55, dtype=bool)]
    diff, lo, hi = paired_diff_bootstrap_ci(a, b, n_boot=2000, seed=0)
    assert abs(diff - 0.40) < 1e-6
    assert lo > 0.25 and hi < 0.55


def test_contingency_to_json_serializable():
    clusters = pd.DataFrame(
        {
            "episode_id": ["e1", "e1", "e2", "e2"],
            "t": [0, 1, 0, 1],
            "cluster_id": np.array([0, 0, 1, 1], dtype=np.int64),
        }
    )
    ep_types = pd.Series(["stall", "push_away"], index=["e1", "e2"], name="primary")
    ag = cluster_type_agreement(clusters, ep_types, level="frame")
    payload = _contingency_to_json(ag.contingency)
    encoded = json.dumps(payload)
    assert "stall" in encoded and "push_away" in encoded


def test_summarize_experiment_writes_json_csv_md(tmp_path):
    cfg = load_config("configs/base.yaml", "configs/experiment/smoke.yaml")
    cfg = replace(cfg, paths=replace(cfg.paths, runs_dir=str(tmp_path)))
    for arm, rate in [("baseline", 0.5), ("random", 0.75)]:
        p = eval_episodes_path(cfg, arm, 0, seed_set="eval")
        p.parent.mkdir(parents=True, exist_ok=True)
        n = 20
        k = int(n * rate)
        df = pd.DataFrame(
            {
                "env_seed": list(range(100000, 100000 + n)),
                "success": [True] * k + [False] * (n - k),
                "max_coverage": [0.98] * k + [0.60] * (n - k),
            }
        )
        df.to_parquet(p, index=False)

    res = summarize_experiment(cfg, arms=("baseline", "random"), seed_set="eval")
    assert set(res["arms"].keys()) == {"baseline", "random"}
    assert "random_minus_baseline" in res["comparisons"]
    analysis_dir = cfg.exp_dir / "analysis"
    assert (analysis_dir / "results_summary.json").exists()
    assert (analysis_dir / "results_table.csv").exists()
    md_path = analysis_dir / "results.md"
    assert md_path.exists()
    md_text = md_path.read_text()
    assert "baseline" in md_text and "random" in md_text
    assert render_markdown(res)


def test_summarize_experiment_step_100k_and_docs_out(tmp_path):
    cfg = load_config("configs/base.yaml", "configs/experiment/smoke.yaml")
    cfg = replace(cfg, paths=replace(cfg.paths, runs_dir=str(tmp_path)))
    p = eval_episodes_path(cfg, "baseline", 0, seed_set="eval", step=100000)
    assert "_step100000/" in str(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "env_seed": list(range(100000, 100010)),
            "success": [True] * 4 + [False] * 6,
            "max_coverage": [0.97] * 4 + [0.65] * 6,
        }
    )
    df.to_parquet(p, index=False)
    docs_out = tmp_path / "docs" / "results.md"
    res = summarize_experiment(cfg, arms=("baseline",), seed_set="eval", step=100000, docs_out=docs_out)
    assert res["train_step"] == 100000
    assert docs_out.exists()
    text = docs_out.read_text()
    assert "truncated" in text.lower()
    assert "billing outage" in text.lower()
    assert "hand-label" in text.lower()
