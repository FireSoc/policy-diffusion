import numpy as np
import pytest
from synthetic_trajectories import make_episode, pose_near_goal, tables

from dengine.analysis.heuristics import (
    FAILURE_TYPES,
    UNCLASSIFIED,
    classify_failures,
    fired_types,
    primary_type,
    stall_windows,
)
from dengine.config import HeuristicsConfig
from dengine.data.schema import validate_consistency, validate_episodes, validate_steps

CFG = HeuristicsConfig()
N = 40


def _static(pose, n=N):
    return [pose] * n


def _ramp_then_hold(peak, final, t_peak=20, n=N):
    """Coverage rising to `peak` at `t_peak`, then sitting at `final`."""
    return list(np.linspace(0.1, peak, t_peak + 1)) + [final] * (n - t_peak - 1)


def _planted():
    """One episode per failure type, plus a success."""
    still = np.full((N, 2), 200.0)
    return {
        "rotation_error": make_episode(1, _ramp_then_hold(0.88, 0.87), _static(pose_near_goal(0, 0, 6))),
        # The observed local optimum: T on the target area, rotated ~115°, coverage ~0.67.
        "wrong_orientation": make_episode(
            7, _ramp_then_hold(0.68, 0.67), _static(pose_near_goal(10, 5, 115))
        ),
        "translation_error": make_episode(2, _ramp_then_hold(0.88, 0.87), _static(pose_near_goal(4, -3, 0))),
        "stall": make_episode(3, [0.55] * N, _static(pose_near_goal(60, 40, 45)), actions=still),
        "push_away": make_episode(4, _ramp_then_hold(0.9, 0.6), _static(pose_near_goal(2, 0, 3))),
        "timeout_low": make_episode(5, [0.3] * N, _static(pose_near_goal(80, 0, 90)), actions=still),
        "success": make_episode(6, _ramp_then_hold(0.97, 0.97), _static(pose_near_goal())),
    }


def test_synthetic_tables_follow_the_schema():
    episodes, steps = tables(*_planted().values())
    validate_episodes(episodes)
    validate_steps(steps)
    validate_consistency(episodes, steps)


def test_planted_failures_get_their_type():
    planted = _planted()
    episodes, steps = tables(*planted.values())
    out = classify_failures(episodes, steps, CFG)
    for name, (ep, _) in planted.items():
        if name != "success":
            assert out.loc[ep["episode_id"], "primary"] == name, name
    assert set(out["primary"]) == set(FAILURE_TYPES)


def test_successes_are_excluded():
    planted = _planted()
    episodes, steps = tables(*planted.values())
    out = classify_failures(episodes, steps, CFG)
    assert planted["success"][0]["episode_id"] not in out.index
    assert len(out) == len(planted) - 1


def test_secondary_types_and_features():
    planted = _planted()
    out = classify_failures(*tables(*planted.values()), CFG)
    push = out.loc[planted["push_away"][0]["episode_id"]]
    # At the peak the block is 2 px and 3° off: both geometric rules hold, behind push_away.
    assert push["secondary"] == ("rotation_error", "translation_error")
    assert push["coverage_drop"] == pytest.approx(0.3)
    assert push["pos_err_px"] == pytest.approx(2.0)
    assert push["ang_err_deg"] == pytest.approx(3.0)
    low = out.loc[planted["timeout_low"][0]["episode_id"]]
    assert low["secondary"] == ("stall",) and low["longest_stall"] == N
    rot = out.loc[planted["rotation_error"][0]["episode_id"]]
    assert rot["pos_err_px"] == pytest.approx(0.0, abs=1e-9) and rot["secondary"] == ()


def test_angle_error_wraps_around():
    # The same physical pose, many turns away and approached from the other side.
    for extra_turns, dtheta in [(3, 6.0), (-2, 6.0), (0, -354.0)]:
        pose = pose_near_goal(0, 0, dtheta)
        pose[2] += extra_turns * 2 * np.pi
        ep = make_episode(1, _ramp_then_hold(0.88, 0.87), _static(pose))
        out = classify_failures(*tables(ep), CFG)
        assert out["ang_err_deg"].iloc[0] == pytest.approx(6.0)
        assert out["primary"].iloc[0] == "rotation_error"


def _features(**kw):
    f = dict(
        max_coverage=0.9,
        final_coverage=0.9,
        coverage_drop=0.0,
        pos_err_px=0.0,
        ang_err_deg=0.0,
        longest_stall=0,
    )
    return {**f, **kw}


@pytest.mark.parametrize(
    "features, expected",
    [
        # Strict ">" thresholds: exactly at the threshold does not fire.
        (_features(max_coverage=CFG.timeout_low_max_coverage), []),
        (_features(max_coverage=CFG.timeout_low_max_coverage - 1e-6), ["timeout_low"]),
        (_features(coverage_drop=CFG.push_away_drop), []),
        (_features(coverage_drop=CFG.push_away_drop + 1e-6), ["push_away"]),
        (_features(ang_err_deg=CFG.rotation_min_deg), []),
        (_features(pos_err_px=CFG.translation_min_px), []),
        # "Near" thresholds are inclusive.
        (
            _features(ang_err_deg=5.0, pos_err_px=CFG.position_near_px),
            ["rotation_error", "translation_error"],
        ),
        (_features(ang_err_deg=5.0, pos_err_px=CFG.position_near_px + 1e-6), ["translation_error"]),
        (_features(pos_err_px=5.0, ang_err_deg=CFG.angle_near_deg + 1e-6), ["rotation_error"]),
        # rotation_error ends (inclusive) where wrong_orientation starts; never both.
        (_features(ang_err_deg=CFG.wrong_orientation_min_deg), ["rotation_error"]),
        (_features(ang_err_deg=CFG.wrong_orientation_min_deg + 1e-6), ["wrong_orientation"]),
        (_features(ang_err_deg=170.0, pos_err_px=CFG.position_near_px + 1e-6), []),
        # Both errors large: neither geometric rule applies.
        (_features(pos_err_px=50.0, ang_err_deg=40.0), []),
        (_features(longest_stall=CFG.stall_window), ["stall"]),
    ],
)
def test_threshold_edges(features, expected):
    assert fired_types(features, CFG) == expected


def test_rotation_translation_tie_break_uses_relative_error():
    f = _features(ang_err_deg=3.0, pos_err_px=2.0)
    assert primary_type(fired_types(f, CFG), f, CFG) == "rotation_error"
    f = _features(ang_err_deg=2.0, pos_err_px=3.0)
    assert primary_type(fired_types(f, CFG), f, CFG) == "translation_error"
    assert primary_type([], _features(), CFG) == UNCLASSIFIED


def test_stall_windows():
    w = CFG.stall_window
    actions = np.full((w + 5, 2), 100.0)
    poses = np.tile([200.0, 200.0, 0.0], (w + 5, 1))
    assert stall_windows(actions, poses, CFG).all()
    assert len(stall_windows(actions[: w - 1], poses[: w - 1], CFG)) == 0  # too short for one window
    # Rotating in place moves no CoG but does move the corners: not a stall.
    spinning = poses.copy()
    spinning[:, 2] = np.linspace(0, 1.0, w + 5)
    assert not stall_windows(actions, spinning, CFG).any()
    # Busy actions: not a stall even though the block is still.
    busy = actions + 50 * np.random.default_rng(0).standard_normal(actions.shape)
    assert not stall_windows(busy, poses, CFG).any()


def test_unclassified_when_nothing_fires():
    # Far from the goal on both axes, moderate coverage, busy actions, no drop.
    ep = make_episode(9, _ramp_then_hold(0.7, 0.7), _static(pose_near_goal(40, 0, 30)))
    out = classify_failures(*tables(ep), CFG)
    assert out["primary"].iloc[0] == UNCLASSIFIED and out["secondary"].iloc[0] == ()
