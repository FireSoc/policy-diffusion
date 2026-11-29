import numpy as np
import pytest

from dengine.eval import pooled_bootstrap_ci, seed_mean_std, summarize_arm, summarize_episodes, wilson_ci


def test_wilson_matches_reference_value():
    # 34/50: lerobot-eval reported pc_success_ci95 = [54.19, 79.24] for our pretrained sanity run.
    lo, hi = wilson_ci(34, 50)
    assert lo == pytest.approx(0.5419, abs=1e-4) and hi == pytest.approx(0.7924, abs=1e-4)


def test_wilson_edges_stay_in_unit_interval():
    lo, hi = wilson_ci(0, 20)
    assert lo == 0.0 and 0 < hi < 0.2
    lo, hi = wilson_ci(20, 20)
    assert 0.8 < lo < 1 and hi == 1.0


@pytest.mark.parametrize("k,n", [(-1, 5), (6, 5), (0, 0)])
def test_wilson_rejects_bad_input(k, n):
    with pytest.raises(ValueError):
        wilson_ci(k, n)


def test_seed_mean_std():
    m, s = seed_mean_std([0.2, 0.4, 0.6])
    assert m == pytest.approx(0.4) and s == pytest.approx(0.2)
    assert seed_mean_std([0.3]) == (0.3, 0.0)


def test_bootstrap_degenerate_and_deterministic():
    assert pooled_bootstrap_ci([[True] * 10, [True] * 5]) == (1.0, 1.0)
    groups = [[True, False] * 50, [True, False, False] * 30]
    a = pooled_bootstrap_ci(groups, n_boot=2000, seed=3)
    assert a == pooled_bootstrap_ci(groups, n_boot=2000, seed=3)
    point = np.mean(np.concatenate([np.asarray(g, float) for g in groups]))
    assert a[0] < point < a[1]


def test_bootstrap_width_close_to_binomial_for_large_n():
    rng = np.random.default_rng(0)
    g = (rng.random(3000) < 0.4).tolist()
    lo, hi = pooled_bootstrap_ci([g], n_boot=4000)
    wlo, whi = wilson_ci(sum(g), len(g))
    assert abs((hi - lo) - (whi - wlo)) < 0.01


def test_summaries():
    s = summarize_episodes([True, False, True, True], [1.0, 0.5, 0.97, 0.99])
    assert s["n_success"] == 3 and s["success_rate"] == 0.75
    assert s["mean_max_coverage"] == pytest.approx(0.865)
    a = summarize_arm([[True, False], [True, True], [False, False]], n_boot=500)
    assert a["per_seed_success_rate"] == [0.5, 1.0, 0.0]
    assert a["success_mean"] == pytest.approx(0.5) and a["pooled_success_rate"] == pytest.approx(0.5)
