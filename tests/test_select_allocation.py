import pytest

from dengine.select.allocation import allocate_budget
from dengine.select.frames import NOISE_CLUSTER


def test_proportional_and_exact_sum():
    alloc = allocate_budget({0: 60, 1: 30, 2: 10}, budget=10, min_cluster_size=1)
    assert alloc == {0: 6, 1: 3, 2: 1}


def test_largest_remainder_rounding():
    # Quotas 11.67, 8.33, 5.0 -> floors 11, 8, 5; the one leftover seat goes to the largest remainder.
    alloc = allocate_budget({0: 70, 1: 50, 2: 30}, budget=25, min_cluster_size=1)
    assert alloc == {0: 12, 1: 8, 2: 5}
    assert sum(alloc.values()) == 25


def test_minimum_one_for_eligible_small_cluster():
    # Cluster 2's quota is 25 * 5/1005 ≈ 0.12: pinned to 1, the other 24 split proportionally.
    alloc = allocate_budget({0: 600, 1: 400, 2: 5}, budget=25, min_cluster_size=5)
    assert alloc[2] == 1
    assert alloc[0] + alloc[1] == 24
    assert (alloc[0], alloc[1]) == (14, 10)  # 24 * 0.6 = 14.4, 24 * 0.4 = 9.6


def test_cluster_below_threshold_and_noise_get_nothing():
    alloc = allocate_budget({0: 50, 1: 4, NOISE_CLUSTER: 100}, budget=5, min_cluster_size=5)
    assert alloc == {0: 5, 1: 0, NOISE_CLUSTER: 0}


def test_single_cluster_gets_everything():
    assert allocate_budget({3: 17}, budget=25, min_cluster_size=5) == {3: 25}


def test_empty_cluster_gets_nothing():
    assert allocate_budget({0: 0, 1: 20}, budget=4, min_cluster_size=0) == {0: 0, 1: 4}


def test_budget_smaller_than_cluster_count_goes_to_largest():
    alloc = allocate_budget({0: 10, 1: 30, 2: 20, 3: 20}, budget=2, min_cluster_size=1)
    assert alloc == {0: 0, 1: 1, 2: 1, 3: 0}  # 2 and 3 tie on size: smaller id wins


def test_budget_equal_to_cluster_count():
    alloc = allocate_budget({0: 100, 1: 1, 2: 1}, budget=3, min_cluster_size=1)
    assert alloc == {0: 1, 1: 1, 2: 1}


def test_no_eligible_cluster_raises():
    with pytest.raises(ValueError, match="no failure cluster"):
        allocate_budget({0: 2, NOISE_CLUSTER: 50}, budget=5, min_cluster_size=5)


def test_does_not_depend_on_input_order():
    sizes = {0: 13, 1: 13, 2: 7, 3: 29}
    reordered = dict(reversed(list(sizes.items())))
    assert allocate_budget(sizes, 11, 1) == allocate_budget(reordered, 11, 1)


@pytest.mark.parametrize("budget", [0, 1, 3, 7, 25, 100])
def test_sums_to_budget_and_respects_minimum(budget):
    sizes = {0: 200, 1: 50, 2: 9, 3: 5, 4: 3}
    alloc = allocate_budget(sizes, budget, min_cluster_size=5)
    assert sum(alloc.values()) == budget
    assert alloc[4] == 0
    if budget >= 4:
        assert all(alloc[c] >= 1 for c in (0, 1, 2, 3))
