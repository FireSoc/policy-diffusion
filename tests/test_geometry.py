import numpy as np
import pytest

from dengine.data.geometry import (
    GOAL_POSE,
    TEE_LOCAL_COG,
    TEE_LOCAL_CORNERS,
    cog_position,
    fit_pose,
    local_to_world,
    pose_error,
    wrap_angle,
)


def test_wrap_angle():
    assert wrap_angle(0.0) == pytest.approx(0.0)
    assert wrap_angle(3 * np.pi / 2) == pytest.approx(-np.pi / 2)
    assert wrap_angle(-7 * np.pi / 2) == pytest.approx(np.pi / 2)
    assert np.all(np.abs(wrap_angle(np.linspace(-20, 20, 101))) <= np.pi)


def test_pose_error_zero_at_goal_and_rotation_about_cog():
    pos, ang = pose_error(GOAL_POSE)
    assert pos[0] == pytest.approx(0.0) and ang[0] == pytest.approx(0.0)
    # Rotating about the CoG changes the angle error only.
    theta = GOAL_POSE[2] + np.radians(10)
    c, s = np.cos(theta), np.sin(theta)
    origin = cog_position(GOAL_POSE)[0] - np.array([[c, -s], [s, c]]) @ TEE_LOCAL_COG
    pos, ang = pose_error(np.array([*origin, theta]))
    assert pos[0] == pytest.approx(0.0, abs=1e-9) and ang[0] == pytest.approx(10.0)


def test_fit_pose_roundtrip():
    rng = np.random.default_rng(0)
    poses = np.column_stack([rng.uniform(50, 450, (20, 2)), rng.uniform(-np.pi, np.pi, 20)])
    world = local_to_world(poses, TEE_LOCAL_CORNERS)  # (20, 8, 2)
    fitted, resid = fit_pose(world.reshape(20, 16))
    np.testing.assert_allclose(fitted[:, :2], poses[:, :2], atol=1e-9)
    np.testing.assert_allclose(wrap_angle(fitted[:, 2] - poses[:, 2]), 0, atol=1e-12)
    assert resid.max() < 1e-9


@pytest.mark.slow
def test_constants_match_gym_pusht():
    from dengine.rollout.runner import make_pusht_env

    env = make_pusht_env()
    _, info = env.reset(seed=0)
    u = env.unwrapped
    np.testing.assert_allclose(info["goal_pose"], GOAL_POSE)
    np.testing.assert_allclose(u.goal_pose, GOAL_POSE)
    corners = np.array([tuple(v) for s in u._block_shapes for v in s.get_vertices()])
    np.testing.assert_allclose(corners, TEE_LOCAL_CORNERS)
    np.testing.assert_allclose(tuple(u.block.center_of_gravity), TEE_LOCAL_COG)
    # Our corner transform agrees with the env's keypoints at the block's current pose.
    np.testing.assert_allclose(
        local_to_world(info["block_pose"], TEE_LOCAL_CORNERS)[0], u.get_keypoints(u._block_shapes), atol=1e-9
    )
    env.close()
