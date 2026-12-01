"""3D box geometry (Waymo vehicle frame)."""

from __future__ import annotations

import numpy as np

_BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def waymo_box_vertices(box: np.ndarray) -> np.ndarray:
    """
    Eight corners for one Waymo 3D box row
    ``[cx, cy, cz, length, width, height, heading]`` in the vehicle frame.
    """
    cx, cy, cz, length, width, height, heading = box
    l2, w2, h2 = length * 0.5, width * 0.5, height * 0.5
    # Same layout as Waymo ``get_upright_3d_box_corners`` (length → local x, width → y).
    corners = np.array(
        [
            [l2, w2, -h2], [-l2, w2, -h2], [-l2, -w2, -h2], [l2, -w2, -h2],
            [l2, w2, h2], [-l2, w2, h2], [-l2, -w2, h2], [l2, -w2, h2],
        ],
        dtype=np.float64,
    )
    c, s = np.cos(heading), np.sin(heading)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return corners @ rot.T + np.array([cx, cy, cz])


def iter_box_edges(box: np.ndarray):
    """Yield ``(start, end)`` segments for one box ``(7,)`` or rows of ``(N, 7)``."""
    if box.ndim == 1:
        boxes = box[np.newaxis, :]
    else:
        boxes = box
    for row in boxes:
        v = waymo_box_vertices(row)
        for i, j in _BOX_EDGES:
            yield v[i], v[j]