"""Transformations between different coordinate systems."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply ``world_from_*`` style transform to row vectors ``(N, 3)``."""
    return points @ transform[:3, :3].T + transform[:3, 3]


def pose_to_transform(pose: np.ndarray) -> np.ndarray:
    """
  Build a 4×4 ``world_from_vehicle`` matrix from ``[roll, pitch, yaw, x, y, z]``
  (radians and meters; Euler convention ``xyz``).
    """
    rot = Rotation.from_euler("xyz", pose[0:3])
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rot.as_matrix()
    transform[:3, 3] = pose[3:6]
    return transform


def invert_transform(transform: np.ndarray) -> np.ndarray:
    """
    Invert a rigid 4×4 transform ``[R | t; 0 1]`` → ``[Rᵀ | -Rᵀ t; 0 1]``.

    Returns a new array; does not mutate the input.
    """
    t = np.asarray(transform, dtype=np.float64)
    if t.shape != (4, 4):
        raise ValueError("transform must have shape (4, 4)")
    r = t[:3, :3]
    tr = t[:3, 3]
    out = np.eye(4, dtype=t.dtype)
    r_inv = r.T
    out[:3, :3] = r_inv
    out[:3, 3] = -r_inv @ tr
    return out