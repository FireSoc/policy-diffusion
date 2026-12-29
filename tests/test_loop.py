import numpy as np

from dengine.analysis.report import paired_diff_bootstrap_ci
from dengine.loop import build_train_jobs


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
