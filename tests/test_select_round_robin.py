from dengine.select.knn_vote import round_robin


def test_contested_episode_goes_to_the_cluster_with_fewer_slots():
    # Both clusters rank episode 7 first; cluster 1 has one slot, cluster 0 has three.
    order = round_robin({0: [7, 1, 2, 3], 1: [7, 9]}, {0: 3, 1: 1})
    assert order[0] == (1, 7)
    assert [e for c, e in order if c == 0] == [1, 2, 3]


def test_picks_interleave_one_per_cluster_per_round():
    order = round_robin({0: [1, 2, 3], 1: [4, 5]}, {0: 3, 1: 2})
    # Cluster 1 has fewer slots (2 vs 3), so it goes first in every round.
    assert order == [(1, 4), (0, 1), (1, 5), (0, 2), (0, 3)]


def test_exhausted_cluster_stops_with_a_shortfall():
    # Cluster 1's only candidate is taken by cluster 0 first (allocation 1 vs 2: cluster 0 goes first).
    order = round_robin({0: [5], 1: [5]}, {0: 1, 1: 2})
    assert order == [(0, 5)]


def test_zero_allocation_and_missing_rankings_pick_nothing():
    order = round_robin({0: [1, 2], -1: [3]}, {0: 2, -1: 0, 4: 1})
    assert order == [(0, 1), (0, 2)]


def test_picks_are_distinct():
    order = round_robin({0: [1, 2, 3, 4], 1: [2, 3, 4, 5], 2: [3, 4, 5, 6]}, {0: 2, 1: 2, 2: 2})
    episodes = [e for _, e in order]
    assert len(episodes) == len(set(episodes)) == 6
