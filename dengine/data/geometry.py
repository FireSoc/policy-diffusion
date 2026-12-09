"""PushT T-block geometry, in the pose convention of `schema.py` (pymunk body origin + angle).

The constants are copied from gym-pusht 0.1.8 (`PushTEnv.add_tee` with scale 30, and `_setup`) so analysis
code does not need the simulator. `tests/test_geometry.py::test_constants_match_gym_pusht` (slow) checks
them against the installed env.
"""

from __future__ import annotations

import numpy as np

# The env's goal pose, `info["goal_pose"]`: fixed for every episode.
GOAL_POSE = np.array([256.0, 256.0, np.pi / 4])

# (8, 2) T corners in the block's local frame, in `PushTEnv.get_keypoints` order (top bar, then stem).
TEE_LOCAL_CORNERS = np.array(
    [
        [-60.0, 0.0],
        [60.0, 0.0],
        [60.0, 30.0],
        [-60.0, 30.0],
        [-15.0, 30.0],
        [15.0, 30.0],
        [15.0, 120.0],
        [-15.0, 120.0],
    ]
)

# Centre of gravity in the local frame. Physics rotates the block about this point, so position error is
# measured here: a pure rotation about the CoG then leaves position error at zero.
TEE_LOCAL_COG = np.array([0.0, 45.0])


def wrap_angle(theta: np.ndarray | float) -> np.ndarray:
    """Map angles to [-π, π). pymunk's `block.angle` is unbounded, so raw differences can be many turns."""
    return (np.asarray(theta, dtype=np.float64) + np.pi) % (2 * np.pi) - np.pi


def _rotation(theta: np.ndarray) -> np.ndarray:
    """(N,) angles -> (N, 2, 2) rotation matrices."""
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def local_to_world(pose: np.ndarray, local: np.ndarray) -> np.ndarray:
    """Body-frame points to world coordinates.

    pose: (N, 3) `[x, y, theta]`, local: (K, 2) -> (N, K, 2), world = R(theta) @ local + [x, y].
    """
    pose = np.asarray(pose, dtype=np.float64).reshape(-1, 3)
    rot = _rotation(pose[:, 2])  # (N, 2, 2)
    return np.einsum("nij,kj->nki", rot, local) + pose[:, None, :2]


def cog_position(pose: np.ndarray) -> np.ndarray:
    """(N, 3) poses -> (N, 2) world position of the block's centre of gravity."""
    return local_to_world(pose, TEE_LOCAL_COG[None])[:, 0]


def pose_error(pose: np.ndarray, goal: np.ndarray = GOAL_POSE) -> tuple[np.ndarray, np.ndarray]:
    """Distance to the goal pose: (position error at the CoG in px, |wrapped angle error| in degrees).

    pose: (N, 3) -> two (N,) arrays. The T has no rotational symmetry, so the angle error is unambiguous.
    """
    pose = np.asarray(pose, dtype=np.float64).reshape(-1, 3)
    pos_err = np.linalg.norm(cog_position(pose) - cog_position(goal), axis=1)
    ang_err = np.degrees(np.abs(wrap_angle(pose[:, 2] - goal[2])))
    return pos_err, ang_err


def fit_pose(world_corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover block poses from world-frame T corners with a 2D rigid (Kabsch) fit.

    world_corners: (N, 8, 2) in `TEE_LOCAL_CORNERS` order -> poses (N, 3) with theta in (-π, π], and the
    per-frame RMS residual (N,) in px. Solves world ≈ R(theta) @ local + [x, y] in closed form.
    """
    world = np.asarray(world_corners, dtype=np.float64).reshape(-1, 8, 2)
    local = TEE_LOCAL_CORNERS
    lc, wc = local.mean(0), world.mean(1)  # (2,), (N, 2)
    # (N, 2, 2) cross-covariance between the centred local and world point sets.
    h = np.einsum("ki,nkj->nij", local - lc, world - wc[:, None])
    theta = np.arctan2(h[:, 0, 1] - h[:, 1, 0], h[:, 0, 0] + h[:, 1, 1])
    rot = _rotation(theta)
    origin = wc - np.einsum("nij,j->ni", rot, lc)
    poses = np.column_stack([origin, theta])
    resid = np.sqrt(((local_to_world(poses, local) - world) ** 2).sum(-1).mean(-1))
    return poses, resid
