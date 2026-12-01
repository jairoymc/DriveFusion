"""
Matplotlib helpers for Waymo sensor / label visualization.

Notebook plotting should go through these entry points (not inline ``plt``):

**``visualization.camera``**
- ``plot_camera_grid_2d_and_3d_boxes`` — 2×3 camera mosaic; 2D labels + projected 3D wireframes
- ``plot_camera_grid_2d_boxes`` / ``plot_camera_grid_projected_3d_boxes`` — single rows

**``visualization.lidar``**
- ``plot_range_image`` / ``plot_range_depth`` — TOP range image views
- ``plot_gt_lidar_3d_and_bev`` — deskewed cloud + GT 3D (row 1) and BEV (row 2)
- ``plot_3d_gt_boxes`` / ``plot_bev_lidar_frame`` — standalone panels

Low-level ``draw_*`` helpers live in the same modules; geometry in ``geometry.*``.
"""

from visualization.camera import (
    draw_xyxy_boxes,
    plot_camera_grid_2d_and_3d_boxes,
    plot_camera_grid_2d_boxes,
    plot_camera_grid_projected_3d_boxes,
    plot_cameras_with_projected_3d_boxes,
)
from visualization.lidar import (
    plot_3d_gt_boxes,
    plot_bev_lidar_frame,
    plot_gt_lidar_3d_and_bev,
    plot_range_depth,
    plot_range_image,
)

__all__ = [
    "draw_xyxy_boxes",
    "plot_camera_grid_2d_and_3d_boxes",
    "plot_camera_grid_2d_boxes",
    "plot_camera_grid_projected_3d_boxes",
    "plot_cameras_with_projected_3d_boxes",
    "plot_3d_gt_boxes",
    "plot_bev_lidar_frame",
    "plot_gt_lidar_3d_and_bev",
    "plot_range_depth",
    "plot_range_image",
]