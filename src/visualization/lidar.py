"""LiDAR range images and 3D / BEV matplotlib plots."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from datasets.waymo import BoxClass, LidarName
from geometry.boxes import iter_box_edges, waymo_box_vertices
from geometry.lidar import compensate_motion, range_image_to_vehicle_xyz
from visualization.styles import BOX_CLASS_COLORS, color_for_class

if TYPE_CHECKING:
    from datasets.waymo import WaymoDataset

_BEV_BOTTOM_EDGES = ((4, 5), (5, 6), (6, 7), (7, 4))
_EGO_XLIM = (-10, 80)
_EGO_YLIM = (-40, 40)
_EGO_ZLIM = (-3, 8)


def configure_ego_3d_axes(ax: Axes, *, elev: float = 25, azim: float = -60) -> None:
    ax.set_xlabel("x forward (m)")
    ax.set_ylabel("y left (m)")
    ax.set_zlabel("z up (m)")
    ax.set_xlim(*_EGO_XLIM)
    ax.set_ylim(*_EGO_YLIM)
    ax.set_zlim(*_EGO_ZLIM)
    ax.view_init(elev=elev, azim=azim)


def configure_bev_axes(ax: Axes) -> None:
    ax.set_xlabel("x forward (m)")
    ax.set_ylabel("y left (m)")
    ax.set_xlim(*_EGO_XLIM)
    ax.set_ylim(*_EGO_YLIM)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)


def draw_3d_box_wireframes(
    ax: Axes,
    boxes: np.ndarray,
    classes: np.ndarray,
    *,
    alpha: float = 0.9,
    linewidth: float = 1.2,
) -> None:
    for bi, box in enumerate(boxes):
        color = color_for_class(classes[bi])
        for p0, p1 in iter_box_edges(box):
            ax.plot(*zip(p0, p1), color=color, linewidth=linewidth, alpha=alpha)


def draw_bev_box_footprints(
    ax: Axes,
    boxes: np.ndarray,
    classes: np.ndarray,
    *,
    linewidth: float = 1.2,
) -> None:
    for bi, box in enumerate(boxes):
        verts = waymo_box_vertices(box)
        color = color_for_class(classes[bi])
        for i, j in _BEV_BOTTOM_EDGES:
            p0, p1 = verts[i], verts[j]
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, linewidth=linewidth)


def draw_ego_reference_frame(ax: Axes, *, scale: float = 6.0) -> None:
    """RGB arrows at ego origin: +x forward (red), +y left (green), +z up (blue)."""
    ax.quiver(
        0, 0, 0, scale, 0, 0, color="red", linewidth=1.6, arrow_length_ratio=0.12, linestyle="-"
    )
    ax.quiver(
        0, 0, 0, 0, scale, 0, color="lime", linewidth=1.6, arrow_length_ratio=0.12, linestyle="-"
    )
    ax.quiver(
        0, 0, 0, 0, 0, scale, color="dodgerblue", linewidth=1.6, arrow_length_ratio=0.12, linestyle="-"
    )
    ax.text(scale, 0, 0, " +x fwd", color="red", fontsize=9)
    ax.text(0, scale, 0, " +y left", color="lime", fontsize=9)
    ax.text(0, 0, scale, " +z up", color="dodgerblue", fontsize=9)


def draw_box_length_arrows(
    ax: Axes,
    boxes: np.ndarray,
    classes: np.ndarray,
    *,
    scale: float = 0.45,
    linewidth: float = 1.0,
) -> None:
    """
  Line from each box center along ``heading``: the **length** axis (not width).

  Waymo heading rotates local +length to the object front-face normal in the
  vehicle xy plane.
  """
    for box, cls in zip(boxes, classes):
        cx, cy, cz, length, *_rest, heading = box
        reach = length * scale
        dx, dy = np.cos(heading) * reach, np.sin(heading) * reach
        ax.plot(
            [cx, cx + dx],
            [cy, cy + dy],
            [cz, cz],
            color=color_for_class(cls),
            linewidth=linewidth,
            linestyle="--",
            alpha=0.85,
        )


def add_box_class_legend(ax: Axes, classes: np.ndarray, *, fontsize: float = 8) -> None:
    seen = sorted({int(c) for c in classes})
    handles = [
        Line2D(
            [0],
            [0],
            color=BOX_CLASS_COLORS.get(c, "#ffffff"),
            linewidth=1.2,
            label=BoxClass(c).name.title(),
        )
        for c in seen
        if c in BOX_CLASS_COLORS
    ]
    if handles:
        ax.legend(handles=handles, loc="upper right", fontsize=fontsize)


def plot_3d_gt_boxes(
    boxes: np.ndarray,
    classes: np.ndarray,
    *,
    figsize=(10, 8),
    title: str = "Ground-truth 3D boxes (vehicle frame)",
    show_reference: bool = True,
    show_length_arrows: bool = True,
    elev: float = 25,
    azim: float = -60,
) -> Figure:
    """Wireframe-only view of ``get_3d_labels`` boxes."""
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    if show_reference:
        draw_ego_reference_frame(ax)
    if boxes.size:
        draw_3d_box_wireframes(ax, boxes, classes)
        if show_length_arrows:
            draw_box_length_arrows(ax, boxes, classes)
        add_box_class_legend(ax, classes)
    configure_ego_3d_axes(ax, elev=elev, azim=azim)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_range_image(range_image: np.ndarray, *, figsize=(14, 5)) -> Figure:
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(range_image)
    ax.set_axis_off()
    fig.tight_layout()
    return fig


def plot_range_depth(
    range_image: np.ndarray,
    *,
    figsize=(18, 3),
    vmin: float = 0.0,
    vmax: float = 75.0,
    title: str = "TOP LiDAR — First Return",
) -> Figure:
    depth = range_image[..., 0]
    valid = np.isfinite(depth) & (depth > 0)
    depth = np.ma.masked_where(~valid, depth)
    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad("black")
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(
        depth,
        cmap=cmap,
        aspect="auto",
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_xlabel("Azimuth sample")
    ax.set_ylabel("LiDAR beam")
    fig.colorbar(im, ax=ax, label="Range (m)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def _top_lidar_points(
    dataset: WaymoDataset,
    segment_id: str,
    timestamp: int,
    *,
    lidar: LidarName = LidarName.TOP,
    point_stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    range_image = dataset.get_lidar_range_image(segment_id, timestamp, lidar=lidar)
    calibration = dataset.get_lidar_calibration(segment_id, lidar=lidar)
    lidar_pose = dataset.get_lidar_pose_range_image(segment_id, timestamp, lidar=lidar)
    vehicle_pose = dataset.get_vehicle_pose(segment_id, timestamp)
    labels = dataset.get_3d_labels(segment_id, timestamp)

    pts_vehicle = range_image_to_vehicle_xyz(range_image, calibration)
    pts_deskewed = compensate_motion(pts_vehicle, lidar_pose, vehicle_pose)
    depth = range_image[..., 0]
    valid = np.isfinite(depth) & (depth > 0)
    color = depth[valid][::point_stride]
    p_raw = pts_vehicle[valid][::point_stride]
    p_desk = pts_deskewed[valid][::point_stride]
    return p_raw, p_desk, color, labels


def plot_lidar_motion_comparison(
    dataset: WaymoDataset,
    segment_id: str,
    timestamp: int,
    *,
    lidar: LidarName = LidarName.TOP,
    point_stride: int = 6,
    range_vmax: float = 75.0,
    figsize=(16, 6),
) -> Figure:
    """Uncompensated vs motion-compensated TOP cloud with 3D GT wireframes."""
    p_raw, p_desk, color, labels = _top_lidar_points(
        dataset, segment_id, timestamp, lidar=lidar, point_stride=point_stride
    )
    boxes = labels["boxes"]
    classes = labels["classes"]

    fig = plt.figure(figsize=figsize)
    for col, pts, title in (
        (1, p_raw, "Uncompensated + GT (labels @ ref; cloud smeared)"),
        (2, p_desk, "Compensated + GT @ frame timestamp"),
    ):
        ax = fig.add_subplot(1, 2, col, projection="3d")
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],
            c=color,
            s=0.2,
            cmap="turbo",
            vmin=0,
            vmax=range_vmax,
            alpha=0.35,
        )
        if boxes.size:
            draw_3d_box_wireframes(ax, boxes, classes)
            add_box_class_legend(ax, classes)
        ax.set_title(title)
        configure_ego_3d_axes(ax)

    fig.suptitle("TOP LiDAR vs ground-truth 3D boxes", y=1.02)
    fig.tight_layout()
    return fig


def plot_bev_lidar_frame(
    dataset: WaymoDataset,
    segment_id: str,
    timestamp: int,
    *,
    lidar: LidarName = LidarName.TOP,
    point_stride: int = 4,
    range_vmax: float = 75.0,
    figsize=(10, 10),
) -> Figure:
    """Bird's-eye view (x–y) of deskewed points and GT box footprints."""
    _p_raw, p_desk, color, labels = _top_lidar_points(
        dataset, segment_id, timestamp, lidar=lidar, point_stride=point_stride
    )
    boxes = labels["boxes"]
    classes = labels["classes"]

    fig, ax = plt.subplots(figsize=figsize)
    _draw_bev_lidar_gt_panel(
        ax, p_desk, color, boxes, classes, range_vmax=range_vmax
    )
    ax.set_title("BEV — deskewed TOP LiDAR + GT footprints")
    fig.tight_layout()
    return fig


def _draw_bev_lidar_gt_panel(
    ax: Axes,
    points_xy: np.ndarray,
    depth_color: np.ndarray,
    boxes: np.ndarray,
    classes: np.ndarray,
    *,
    range_vmax: float,
) -> None:
    ax.scatter(
        points_xy[:, 0],
        points_xy[:, 1],
        c=depth_color,
        s=0.4,
        cmap="turbo",
        vmin=0,
        vmax=range_vmax,
        alpha=0.5,
        linewidths=0,
    )
    if boxes.size:
        draw_bev_box_footprints(ax, boxes, classes)
        add_box_class_legend(ax, classes)
    configure_bev_axes(ax)


def _draw_compensated_3d_gt_panel(
    ax: Axes,
    points: np.ndarray,
    depth_color: np.ndarray,
    boxes: np.ndarray,
    classes: np.ndarray,
    *,
    range_vmax: float,
    show_reference: bool,
    show_length_arrows: bool,
) -> None:
    if show_reference:
        draw_ego_reference_frame(ax)
    ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=depth_color,
        s=0.2,
        cmap="turbo",
        vmin=0,
        vmax=range_vmax,
        alpha=0.35,
    )
    if boxes.size:
        draw_3d_box_wireframes(ax, boxes, classes)
        if show_length_arrows:
            draw_box_length_arrows(ax, boxes, classes)
        add_box_class_legend(ax, classes)
    configure_ego_3d_axes(ax)


def plot_gt_lidar_3d_and_bev(
    dataset: WaymoDataset,
    segment_id: str,
    timestamp: int,
    *,
    lidar: LidarName = LidarName.TOP,
    point_stride_3d: int = 6,
    point_stride_bev: int = 4,
    range_vmax: float = 75.0,
    figsize: tuple[float, float] = (14, 14),
    show_reference: bool = True,
    show_length_arrows: bool = True,
) -> Figure:
    """Two rows: deskewed TOP LiDAR + GT 3D wireframes, then BEV."""
    _p0, p_desk, color_3d, labels = _top_lidar_points(
        dataset, segment_id, timestamp, lidar=lidar, point_stride=point_stride_3d
    )
    _p1, p_bev, color_bev, _ = _top_lidar_points(
        dataset, segment_id, timestamp, lidar=lidar, point_stride=point_stride_bev
    )
    boxes, classes = labels["boxes"], labels["classes"]

    fig = plt.figure(figsize=figsize)
    ax3d = fig.add_subplot(2, 1, 1, projection="3d")
    _draw_compensated_3d_gt_panel(
        ax3d,
        p_desk,
        color_3d,
        boxes,
        classes,
        range_vmax=range_vmax,
        show_reference=show_reference,
        show_length_arrows=show_length_arrows,
    )
    ax3d.set_title("Deskewed TOP LiDAR + ground-truth 3D boxes")

    ax_bev = fig.add_subplot(2, 1, 2)
    _draw_bev_lidar_gt_panel(ax_bev, p_bev, color_bev, boxes, classes, range_vmax=range_vmax)
    ax_bev.set_title("BEV — deskewed TOP LiDAR + GT footprints")

    fig.suptitle(f"3D labels & TOP LiDAR @ ts={timestamp}", y=1.01)
    fig.tight_layout()
    return fig