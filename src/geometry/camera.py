"""Vehicle-frame 3D points → Waymo pinhole image (global shutter, no distortion)."""

from __future__ import annotations

import numpy as np

from geometry.boxes import waymo_box_vertices


def vehicle_points_to_uv(
    points_vehicle: np.ndarray,
    calibration: dict[str, object],
    *,
    min_depth: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Project ``(N, 3)`` vehicle-frame XYZ to pixel ``(u, v)``.

    Uses Waymo camera model: extrinsic is **camera → vehicle**; intrinsic
    ``u = (-y/x) * f_u + c_u``, ``v = (-z/x) * f_v + c_v`` in the camera frame
    (+x along the lens barrel).
    """
    pts = np.asarray(points_vehicle, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points_vehicle must be (N, 3)")

    t_cam_to_vehicle = np.asarray(calibration["extrinsic_4x4"], dtype=np.float64)
    vehicle_to_cam = np.linalg.inv(t_cam_to_vehicle)
    k = calibration["intrinsic"]

    homo = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
    pc = (vehicle_to_cam @ homo.T).T[:, :3]
    x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]
    ok = x > min_depth

    u = np.full(pts.shape[0], np.nan, dtype=np.float64)
    v = np.full(pts.shape[0], np.nan, dtype=np.float64)
    u[ok] = (-y[ok] / x[ok]) * k["f_u"] + k["c_u"]
    v[ok] = (-z[ok] / x[ok]) * k["f_v"] + k["c_v"]
    return u, v, ok & np.isfinite(u) & np.isfinite(v)


def box_edges_in_image(
    box: np.ndarray,
    calibration: dict[str, object],
    *,
    margin_px: float = 0.0,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """
    3D wireframe segments that project in front of the camera.

    Returns UV segments; callers can clip to the image rectangle.
    """
    verts = waymo_box_vertices(box)
    u, v, ok = vehicle_points_to_uv(verts, calibration)
    width = int(calibration["width"])
    height = int(calibration["height"])
    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for i, j in (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ):
        if not (ok[i] and ok[j]):
            continue
        p0, p1 = (float(u[i]), float(v[i])), (float(u[j]), float(v[j]))
        # Skip if both endpoints are clearly outside the image (with margin).
        def near_frame(px: float, py: float) -> bool:
            return (
                -margin_px <= px < width + margin_px
                and -margin_px <= py < height + margin_px
            )

        if near_frame(*p0) or near_frame(*p1):
            segs.append((p0, p1))
    return segs


def count_boxes_visible_in_camera(
    boxes: np.ndarray,
    calibration: dict[str, object],
) -> int:
    n = 0
    for box in boxes:
        if box_edges_in_image(box, calibration):
            n += 1
    return n


def count_boxes_behind_ego(boxes: np.ndarray) -> int:
    """``lidar_box`` centers with ``cx < 0`` (+x is forward in the vehicle frame)."""
    if boxes.size == 0:
        return 0
    return int(np.sum(boxes[:, 0] < 0))