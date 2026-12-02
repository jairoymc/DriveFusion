"""Lidar data transformations."""

import numpy as np

def range_image_to_vehicle_xyz(range_image: np.ndarray, cal: dict) -> np.ndarray:
    """
    Waymo TOP return-1 range image → Cartesian points in the vehicle frame.

    Uses spherical coords in the LiDAR sensor frame, then ``cal["extrinsic_4x4"]``
    (sensor → vehicle). ``range_image`` shape ``(H, W, C)``; channel 0 is range (m).

    Returns ``(H, W, 3)`` XYZ in vehicle coordinates.
    """
    r = range_image[..., 0].astype(np.float64)
    _, w = r.shape # Width represents the number of columns (aka azimuths) in the range image
    extrinsic = cal["extrinsic_4x4"]
    # Row 0 = top of image = max inclination; Waymo stores inclinations in opposite order.
    values = np.asarray(cal["beam_inclination"]["values"])
    if values.ndim == 0 or values.size == 0 or not np.isfinite(values).all():
        # If the beam inclinations are not provided, we use a linear interpolation between the minimum and maximum inclinations.
        h = r.shape[0]
        incl_min = float(cal["beam_inclination"]["min"])
        incl_max = float(cal["beam_inclination"]["max"])
        incl = np.linspace(incl_max, incl_min, h, dtype=np.float64)
    else:
        # If the beam inclinations are provided, we use the provided values.
        incl = values[::-1].astype(np.float64)

    # Yaw of LiDAR +x in vehicle frame; centers column mapping on vehicle forward (+x).
    az_correction = np.arctan2(extrinsic[1, 0], extrinsic[0, 0])
    # Columns span azimuth π → −π (left = −x, center ≈ +x per Waymo layout).
    ratios = (np.arange(w, 0, -1) - 0.5) / w
    azimuth = (ratios * 2.0 - 1.0) * np.pi - az_correction

    az = azimuth[np.newaxis, :]
    inc = incl[:, np.newaxis]
    x = np.cos(az) * np.cos(inc) * r
    y = np.sin(az) * np.cos(inc) * r
    z = np.sin(inc) * r
    pts_sensor = np.stack([x, y, z], axis=-1)

    rot, trans = extrinsic[:3, :3], extrinsic[:3, 3]
    return pts_sensor @ rot.T + trans

import numpy as np
from scipy.spatial.transform import Rotation

def compensate_motion(
    points: np.ndarray,
    lidar_pose: np.ndarray,
    vehicle_pose: np.ndarray,
) -> np.ndarray:
    """
    Compensate for ego-motion during a LiDAR sweep.

    Parameters
    ----------
    points : np.ndarray, shape (..., 3)
        XYZ points in the vehicle frame at acquisition time.

    lidar_pose : np.ndarray, shape (..., 6)
        Per-point vehicle-to-world poses:
        [roll, pitch, yaw, x, y, z].
        Angles in radians, translations in meters.

    vehicle_pose : np.ndarray, shape (4, 4)
        Reference vehicle-to-world transformation.

    Returns
    -------
    np.ndarray, shape (..., 3)
        Motion-compensated points in the reference vehicle frame.
    """
    if points.shape[-1] != 3:
        raise ValueError("Points must have 3 channels")

    if lidar_pose.shape != (*points.shape[:-1], 6):
        raise ValueError("Points and LiDAR poses must correspond")

    if vehicle_pose.shape != (4, 4):
        raise ValueError("Vehicle pose must have shape (4, 4)")

    original_shape = points.shape

    points = points.reshape(-1, 3) # Reshape the points into a 2D array for the rotation and translation
    poses = lidar_pose.reshape(-1, 6) # Reshape the lidar poses into a 2D array for the rotation and translation

    # Per-point vehicle-to-world rotation and translation
    rotations = Rotation.from_euler("xyz", poses[:, :3])
    translations = poses[:, 3:]

    # Reference vehicle-to-world rotation and translation
    R_ref = vehicle_pose[:3, :3]
    t_ref = vehicle_pose[:3, 3]

    # Transform acquisition-frame points into reference vehicle frame
    compensated = (
        rotations.apply(points) + (translations - t_ref)
    ) @ R_ref

    return compensated.reshape(original_shape)