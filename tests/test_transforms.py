import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from geometry.transforms import invert_transform, pose_to_transform, transform_points


def _random_rigid() -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = Rotation.random(random_state=0).as_matrix()
    t[:3, 3] = [4.0, -1.5, 0.25]
    return t


def test_invert_transform_is_inverse():
    t = _random_rigid()
    inv = invert_transform(t)
    assert np.allclose(inv @ t, np.eye(4), atol=1e-9)
    assert np.allclose(t @ inv, np.eye(4), atol=1e-9)


def test_transform_points_roundtrip():
    t = _random_rigid()
    points = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, -1.0]])
    roundtrip = transform_points(transform_points(points, t), invert_transform(t))
    assert np.allclose(roundtrip, points, atol=1e-9)


def test_pose_to_transform_matches_scipy():
    pose = np.array([0.05, -0.1, 0.2, 10.0, 20.0, -3.0])
    t = pose_to_transform(pose)
    expected = np.eye(4)
    expected[:3, :3] = Rotation.from_euler("xyz", pose[:3]).as_matrix()
    expected[:3, 3] = pose[3:]
    assert np.allclose(t, expected, atol=1e-9)


def test_invert_transform_rejects_bad_shape():
    with pytest.raises(ValueError, match="4, 4"):
        invert_transform(np.eye(3))