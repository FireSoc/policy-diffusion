import json

import numpy as np
import pytest

from dengine.config import SelectConfig
from dengine.data.schema import state_vector
from dengine.select import random as random_sel
from dengine.select import targeted_clip, targeted_state
from dengine.select.frames import NOISE_CLUSTER, FailureFrames, PoolFrames
from dengine.select.selection import (
    frame_imbalance,
    jaccard,
    read_selected_ids,
    selection_log_path,
    write_selection_log,
)

SELECTORS = [random_sel, targeted_clip, targeted_state]
TARGETED = [targeted_clip, targeted_state]
CFG = SelectConfig(k_neighbors=10, min_cluster_size=5)
DIM = 16  # embedding size; real CLIP is 512, but any D works
FRAMES_PER_DEMO = 20

# Planted failure clusters: failure frame count, and how many pool demos are planted near each.
CLUSTER_FRAMES = {0: 60, 1: 30, 2: 10}
PLANTED_DEMOS = {0: 8, 1: 5, 2: 3}
N_DISTRACTORS = 40
BUDGET = 10  # -> allocation 6 / 3 / 1


def _poses(rng, centre, n, spread):
    """n state vectors (n, 6) around centre = (agent_x, agent_y, block_x, block_y, theta)."""
    c = np.asarray(centre, dtype=float)
    noisy = c + rng.normal(0, 1, size=(n, 5)) * np.array([spread, spread, spread, spread, 0.02])
    return state_vector(noisy[:, :2], noisy[:, 2:])


def _planted_world(seed=0):
    """Failure clusters, plus pool demos planted near each cluster and distractor demos elsewhere.

    Each cluster c has a centre in embedding space (a random direction) and in state space (a pose).
    Returns (pool_lengths, failures, pool_frames, planted) where planted[c] is the set of pool ids
    planted near cluster c.
    """
    rng = np.random.default_rng(seed)
    emb_centres = rng.normal(size=(4, DIM))  # rows 0-2: clusters; row 3: distractors
    state_centres = [(100, 100, 150, 150, 0.0), (400, 100, 350, 150, 1.5), (100, 400, 150, 350, -2.0)]

    # Failure frames, plus a few noise frames that belong to no cluster.
    f_cluster, f_emb, f_state = [], [], []
    for c, n in CLUSTER_FRAMES.items():
        f_cluster += [c] * n
        f_emb.append(emb_centres[c] + 0.05 * rng.normal(size=(n, DIM)))
        f_state.append(_poses(rng, state_centres[c], n, spread=3.0))
    f_cluster += [NOISE_CLUSTER] * 5
    f_emb.append(rng.normal(size=(5, DIM)))
    f_state.append(_poses(rng, (256, 256, 256, 256, 0.7), 5, spread=100.0))
    n_fail = len(f_cluster)
    failures = FailureFrames(
        episode_id=np.array([f"baseline_s0__selection__{200_000 + i // 10}" for i in range(n_fail)]),
        t=np.arange(n_fail) % 10,
        cluster_id=np.array(f_cluster),
        embedding=np.concatenate(f_emb),  # (N, DIM)
        state=np.concatenate(f_state),  # (N, 6)
    )

    # Pool: non-contiguous episode ids, shuffled so planted demos aren't the lowest ids.
    n_pool = sum(PLANTED_DEMOS.values()) + N_DISTRACTORS
    ids = rng.permutation(np.arange(0, 3 * n_pool, 3))[:n_pool].tolist()
    planted, p_ep, p_emb, p_state = {}, [], [], []
    for c, n_demos in PLANTED_DEMOS.items():
        planted[c] = {ids.pop() for _ in range(n_demos)}
        for e in planted[c]:
            p_ep += [e] * FRAMES_PER_DEMO
            p_emb.append(emb_centres[c] + 0.05 * rng.normal(size=(FRAMES_PER_DEMO, DIM)))
            p_state.append(_poses(rng, state_centres[c], FRAMES_PER_DEMO, spread=3.0))
    for e in ids:  # distractors: far from every cluster in both spaces
        p_ep += [e] * FRAMES_PER_DEMO
        p_emb.append(emb_centres[3] + 0.3 * rng.normal(size=(FRAMES_PER_DEMO, DIM)))
        p_state.append(_poses(rng, (400, 400, 380, 380, 3.0), FRAMES_PER_DEMO, spread=20.0))
    pool_frames = PoolFrames(
        episode_id=np.array(p_ep),
        t=np.tile(np.arange(FRAMES_PER_DEMO), len(p_ep) // FRAMES_PER_DEMO),
        embedding=np.concatenate(p_emb),  # (M, DIM)
        state=np.concatenate(p_state),  # (M, 6)
    )
    # Lengths vary between demos, as in lerobot/pusht; only frame accounting uses them.
    pool_lengths = {int(e): 100 + int(e) % 50 for e in set(p_ep)}
    return pool_lengths, failures, pool_frames, planted


@pytest.fixture(scope="module")
def world():
    return _planted_world()


# ---- properties every selector must have -------------------------------------------------------------


@pytest.mark.parametrize("selector", SELECTORS, ids=lambda m: m.ARM)
def test_exact_budget_unique_pool_only(selector, world):
    pool_lengths, failures, pool_frames, _ = world
    sel = selector.select(pool_lengths, failures, pool_frames, BUDGET, 0, CFG)
    assert sel.arm == selector.ARM
    assert len(sel.episode_ids) == BUDGET
    assert len(set(sel.episode_ids)) == BUDGET
    assert set(sel.episode_ids) <= set(pool_lengths)


@pytest.mark.parametrize("selector", SELECTORS, ids=lambda m: m.ARM)
def test_deterministic_under_seed(selector, world):
    pool_lengths, failures, pool_frames, _ = world
    a = selector.select(pool_lengths, failures, pool_frames, BUDGET, 3, CFG)
    b = selector.select(pool_lengths, failures, pool_frames, BUDGET, 3, CFG)
    assert a == b


@pytest.mark.parametrize("selector", SELECTORS, ids=lambda m: m.ARM)
def test_budget_larger_than_pool_raises(selector, world):
    pool_lengths, failures, pool_frames, _ = world
    with pytest.raises(ValueError, match="exceeds the pool size"):
        selector.select(pool_lengths, failures, pool_frames, len(pool_lengths) + 1, 0, CFG)


@pytest.mark.parametrize("selector", SELECTORS, ids=lambda m: m.ARM)
def test_log_written_with_expected_fields(selector, world, tmp_path):
    pool_lengths, failures, pool_frames, _ = world
    sel = selector.select(pool_lengths, failures, pool_frames, BUDGET, 0, CFG)
    path = write_selection_log(sel, tmp_path)
    assert path == tmp_path / "selections" / f"{selector.ARM}.json"
    log = json.loads(path.read_text())
    assert {"arm", "seed", "budget", "episode_ids", "frames_added"} <= set(log)
    assert log["frames_added"] == sum(pool_lengths[e] for e in sel.episode_ids)
    assert read_selected_ids(tmp_path, selector.ARM) == sel.episode_ids
    if selector in TARGETED:
        assert {"allocation", "clusters", "fallback", "params"} <= set(log)
        for c in log["clusters"]:
            assert {"cluster_id", "allocation", "chosen", "shortfall", "scores"} <= set(c)


def test_random_changes_with_seed(world):
    pool_lengths, failures, pool_frames, _ = world
    picks = {
        random_sel.select(pool_lengths, failures, pool_frames, BUDGET, s, CFG).episode_ids for s in range(5)
    }
    assert len(picks) == 5


def test_random_ignores_dict_order(world):
    pool_lengths = world[0]
    reordered = dict(reversed(list(pool_lengths.items())))
    a = random_sel.select(pool_lengths, None, None, BUDGET, 0, CFG)
    b = random_sel.select(reordered, None, None, BUDGET, 0, CFG)
    assert a.episode_ids == b.episode_ids


# ---- targeted selectors ------------------------------------------------------------------------------


@pytest.mark.parametrize("selector", TARGETED, ids=lambda m: m.ARM)
def test_planted_clusters_are_recovered(selector, world):
    pool_lengths, failures, pool_frames, planted = world
    sel = selector.select(pool_lengths, failures, pool_frames, BUDGET, 0, CFG)
    by_cluster = {c["cluster_id"]: c for c in sel.log["clusters"]}
    assert {c: by_cluster[c]["allocation"] for c in CLUSTER_FRAMES} == {0: 6, 1: 3, 2: 1}
    for c in CLUSTER_FRAMES:
        assert len(by_cluster[c]["chosen"]) == by_cluster[c]["allocation"]
        assert set(by_cluster[c]["chosen"]) <= planted[c]
    assert sel.log["fallback"] == []


def test_both_targeted_arms_share_the_allocation(world):
    logs = [s.select(*world[:3], BUDGET, 0, CFG).log for s in TARGETED]
    assert logs[0]["allocation"] == logs[1]["allocation"]


@pytest.mark.parametrize("selector", TARGETED, ids=lambda m: m.ARM)
def test_result_does_not_depend_on_pool_row_order(selector, world):
    pool_lengths, failures, pool_frames, _ = world
    perm = np.random.default_rng(1).permutation(len(pool_frames.t))
    shuffled = PoolFrames(
        episode_id=pool_frames.episode_id[perm],
        t=pool_frames.t[perm],
        embedding=pool_frames.embedding[perm],
        state=pool_frames.state[perm],
    )
    a = selector.select(pool_lengths, failures, pool_frames, BUDGET, 0, CFG)
    b = selector.select(pool_lengths, failures, shuffled, BUDGET, 0, CFG)
    assert a.episode_ids == b.episode_ids


def _single_cluster_world(n_pool=12, identical=False):
    """One failure cluster of 10 frames at a point; pool demo 0 sits exactly on it, the rest far away.

    With identical=True every pool frame is the same point, so every episode ties.
    """
    point_emb = np.ones(DIM)
    point_state = state_vector([[100.0, 100.0]], [[200.0, 200.0, 0.5]])[0]
    failures = FailureFrames(
        episode_id=np.array(["f"] * 10),
        t=np.arange(10),
        cluster_id=np.zeros(10, dtype=int),
        embedding=np.tile(point_emb, (10, 1)),
        state=np.tile(point_state, (10, 1)),
    )
    emb = np.tile(point_emb, (n_pool, 1))
    state = np.tile(point_state, (n_pool, 1))
    if not identical:
        emb[1:] = -point_emb  # opposite direction: cosine -1
        state[1:, :4] += 300.0
    pool_frames = PoolFrames(
        episode_id=np.arange(n_pool), t=np.zeros(n_pool, dtype=int), embedding=emb, state=state
    )
    return {e: 50 for e in range(n_pool)}, failures, pool_frames


@pytest.mark.parametrize("selector", TARGETED, ids=lambda m: m.ARM)
def test_fallback_fills_shortfall_and_is_logged(selector):
    # k=1: every failure frame votes only for demo 0, so the cluster can fill 1 of its 3 slots.
    pool_lengths, failures, pool_frames = _single_cluster_world()
    sel = selector.select(
        pool_lengths, failures, pool_frames, 3, 0, SelectConfig(k_neighbors=1, min_cluster_size=1)
    )
    assert sel.episode_ids[0] == 0
    assert len(sel.episode_ids) == 3
    assert sel.log["clusters"][0]["shortfall"] == 2
    assert [f["episode_id"] for f in sel.log["fallback"]] == list(sel.episode_ids[1:])


@pytest.mark.parametrize("selector", TARGETED, ids=lambda m: m.ARM)
def test_ties_broken_by_seed(selector):
    # Every pool frame is identical, so all episodes tie and only the seed decides.
    pool_lengths, failures, pool_frames = _single_cluster_world(n_pool=30, identical=True)
    cfg = SelectConfig(k_neighbors=30, min_cluster_size=1)
    a = selector.select(pool_lengths, failures, pool_frames, 3, 0, cfg)
    assert a == selector.select(pool_lengths, failures, pool_frames, 3, 0, cfg)
    others = {
        selector.select(pool_lengths, failures, pool_frames, 3, s, cfg).episode_ids for s in range(1, 6)
    }
    assert others - {a.episode_ids}


@pytest.mark.parametrize("selector", TARGETED, ids=lambda m: m.ARM)
def test_non_pool_frames_are_rejected(selector, world):
    pool_lengths, failures, pool_frames, _ = world
    leaked = dict(pool_lengths)
    leaked.pop(int(pool_frames.episode_id[0]))  # that episode now belongs to the initial train set
    with pytest.raises(ValueError, match="non-pool"):
        selector.select(leaked, failures, pool_frames, BUDGET, 0, CFG)


def test_missing_feature_raises(world):
    pool_lengths, failures, pool_frames, _ = world
    no_emb = PoolFrames(pool_frames.episode_id, pool_frames.t, state=pool_frames.state)
    with pytest.raises(ValueError, match="embedding"):
        targeted_clip.select(pool_lengths, failures, no_emb, BUDGET, 0, CFG)
    no_state = PoolFrames(pool_frames.episode_id, pool_frames.t, embedding=pool_frames.embedding)
    with pytest.raises(ValueError, match="state"):
        targeted_state.select(pool_lengths, failures, no_state, BUDGET, 0, CFG)


def test_frames_inputs_validate_shapes():
    with pytest.raises(ValueError, match="row counts"):
        PoolFrames(episode_id=np.arange(3), t=np.arange(2))
    with pytest.raises(ValueError, match="shape"):
        PoolFrames(episode_id=np.arange(2), t=np.arange(2), state=np.zeros((2, 5)))


# ---- cross-arm helpers -------------------------------------------------------------------------------


def test_jaccard():
    assert jaccard([1, 2, 3], [2, 3, 4]) == pytest.approx(2 / 4)
    assert jaccard([1], [2]) == 0.0
    assert jaccard([1, 2], [2, 1]) == 1.0
    assert jaccard([], []) == 1.0


def test_frame_imbalance_flags_pairs_over_tolerance():
    frames = {"random": 3000, "targeted_clip": 3400, "targeted_state": 3600}
    flagged = frame_imbalance(frames, tolerance=0.15)
    assert [(a, b) for a, b, _ in flagged] == [("random", "targeted_state")]
    assert flagged[0][2] == pytest.approx(0.2)
    assert frame_imbalance(frames, tolerance=0.25) == []


def test_selection_log_path():
    assert selection_log_path("runs/exp", "random").as_posix() == "runs/exp/selections/random.json"


@pytest.mark.parametrize("selector", TARGETED, ids=lambda m: m.ARM)
def test_fallback_prefers_episodes_hit_by_any_failure_frame(selector):
    # Cluster 0 (10 frames) sits on demo 0; 3 noise frames sit on demo 5; every other demo is far from
    # both. With k=1, cluster 0 fills 1 of its 3 slots; the fallback must take demo 5 (hit by noise
    # frames) before any zero-hit demo.
    a_emb, b_emb = np.eye(DIM)[0], np.eye(DIM)[1]
    a_state = state_vector([[100.0, 100.0]], [[200.0, 200.0, 0.5]])[0]
    b_state = state_vector([[400.0, 400.0]], [[100.0, 100.0, 2.0]])[0]
    failures = FailureFrames(
        episode_id=np.array(["f"] * 13),
        t=np.arange(13),
        cluster_id=np.array([0] * 10 + [NOISE_CLUSTER] * 3),
        embedding=np.vstack([np.tile(a_emb, (10, 1)), np.tile(b_emb, (3, 1))]),  # (13, DIM)
        state=np.vstack([np.tile(a_state, (10, 1)), np.tile(b_state, (3, 1))]),  # (13, 6)
    )
    n_pool = 12
    emb = np.tile(-(a_emb + b_emb), (n_pool, 1))  # far from both in cosine
    state = np.tile(state_vector([[300.0, 50.0]], [[450.0, 450.0, -1.0]])[0], (n_pool, 1))
    emb[0], state[0] = a_emb, a_state
    emb[5], state[5] = b_emb, b_state
    pool_frames = PoolFrames(
        episode_id=np.arange(n_pool), t=np.zeros(n_pool, dtype=int), embedding=emb, state=state
    )

    sel = selector.select(
        {e: 50 for e in range(n_pool)},
        failures,
        pool_frames,
        3,
        0,
        SelectConfig(k_neighbors=1, min_cluster_size=1),
    )
    assert sel.episode_ids[:2] == (0, 5)
    assert sel.log["fallback"][0] == {"episode_id": 5, "hits_all_failures": 3}
    assert sel.log["fallback"][1]["hits_all_failures"] == 0


def test_state_selector_normalises_so_angle_counts():
    # Two clusters at the same position, differing only in block angle. Planted demos match each
    # cluster's angle but jitter in position by ~15 px; raw pixel distance would be dominated by that
    # jitter (sin/cos differ by at most 2), so only per-dimension normalisation recovers the clusters.
    rng = np.random.default_rng(0)
    centre = (200.0, 200.0, 250.0, 250.0)
    thetas = {0: 0.0, 1: np.pi / 2}
    failures = FailureFrames(
        episode_id=np.array(["f"] * 40),
        t=np.arange(40),
        cluster_id=np.repeat([0, 1], 20),
        embedding=np.zeros((40, DIM)),  # unused by targeted_state
        state=np.vstack([_poses(rng, (*centre, thetas[c]), 20, spread=0.0) for c in (0, 1)]),  # (40, 6)
    )
    planted = {0: set(range(0, 4)), 1: set(range(4, 8))}
    rows = []
    for c, ids in planted.items():
        rows += [(e, _poses(rng, (*centre, thetas[c]), FRAMES_PER_DEMO, spread=15.0)) for e in ids]
    for e in range(8, 28):  # distractors anywhere on the table, any angle
        xy = rng.uniform(0, 512, size=4)
        rows.append((e, _poses(rng, (*xy, rng.uniform(-np.pi, np.pi)), FRAMES_PER_DEMO, spread=15.0)))
    pool_frames = PoolFrames(
        episode_id=np.repeat([e for e, _ in rows], FRAMES_PER_DEMO),
        t=np.tile(np.arange(FRAMES_PER_DEMO), len(rows)),
        embedding=None,
        state=np.vstack([s for _, s in rows]),  # (M, 6)
    )

    sel = targeted_state.select(
        {e: FRAMES_PER_DEMO for e, _ in rows},
        failures,
        pool_frames,
        4,
        0,
        SelectConfig(k_neighbors=10, min_cluster_size=5),
    )
    chosen = {c["cluster_id"]: set(c["chosen"]) for c in sel.log["clusters"]}
    assert chosen[0] <= planted[0] and chosen[1] <= planted[1]
    assert len(chosen[0]) == len(chosen[1]) == 2
