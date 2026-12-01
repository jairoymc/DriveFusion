"""Camera image overlays."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from datasets.waymo import CameraName

from geometry.camera import (
    box_edges_in_image,
    count_boxes_behind_ego,
    count_boxes_visible_in_camera,
)
from visualization.styles import color_for_class

if TYPE_CHECKING:
    from datasets.waymo import WaymoDataset

# Ring layout: no REAR camera on Waymo perception rig (5 facing forward / sides).
_CAMERA_GRID: tuple[tuple[CameraName | None, ...], ...] = (
    (CameraName.FRONT_LEFT, CameraName.FRONT, CameraName.FRONT_RIGHT),
    (CameraName.SIDE_LEFT, None, CameraName.SIDE_RIGHT),
)


def draw_xyxy_boxes(
    ax: Axes,
    boxes: np.ndarray,
    *,
    edgecolor: str = "lime",
    linewidth: float = 1.5,
) -> None:
    """Draw Waymo ``get_2d_boxes`` rows as xyxy rectangles."""
    for x_min, y_min, x_max, y_max in boxes:
        ax.add_patch(
            patches.Rectangle(
                (x_min, y_min),
                x_max - x_min,
                y_max - y_min,
                linewidth=linewidth,
                edgecolor=edgecolor,
                facecolor="none",
            )
        )


def _render_2d_camera_axis(
    ax: Axes,
    dataset: WaymoDataset,
    segment_id: str,
    timestamp: int,
    camera: CameraName | None,
    *,
    edgecolor: str = "lime",
) -> None:
    if camera is None:
        ax.set_axis_off()
        ax.set_title("no rear camera")
        return
    image = dataset.get_camera_image(segment_id, timestamp, camera=camera)
    boxes = dataset.get_2d_boxes(segment_id, timestamp, camera=camera)
    ax.imshow(image)
    draw_xyxy_boxes(ax, boxes, edgecolor=edgecolor)
    ax.set_title(f"{camera.name} ({len(boxes)} boxes)")
    ax.set_axis_off()


def _render_3d_camera_axis(
    ax: Axes,
    dataset: WaymoDataset,
    segment_id: str,
    timestamp: int,
    camera: CameraName | None,
    boxes: np.ndarray,
    classes: np.ndarray,
    n_rear: int,
) -> None:
    if camera is None:
        ax.set_axis_off()
        ax.text(
            0.5,
            0.55,
            "no rear camera",
            ha="center",
            va="center",
            fontsize=12,
            transform=ax.transAxes,
        )
        ax.text(
            0.5,
            0.4,
            f"{n_rear} 3D box{'es' if n_rear != 1 else ''} behind ego\n(cx < 0)",
            ha="center",
            va="center",
            fontsize=11,
            transform=ax.transAxes,
        )
        return
    cal = dataset.get_camera_calibration(segment_id, camera=camera)
    image = dataset.get_camera_image(segment_id, timestamp, camera=camera)
    ax.imshow(image)
    drawn = draw_projected_3d_boxes(ax, boxes, classes, cal)
    ax.set_title(f"{camera.name} ({drawn} projected)")
    ax.set_axis_off()


def _fill_camera_grid(
    axes: np.ndarray,
    dataset: WaymoDataset,
    segment_id: str,
    timestamp: int,
    mode: str,
    *,
    edgecolor: str = "lime",
    boxes_3d: np.ndarray | None = None,
    classes_3d: np.ndarray | None = None,
    n_rear: int = 0,
) -> None:
    for r, row in enumerate(_CAMERA_GRID):
        for c, camera in enumerate(row):
            ax = axes[r, c]
            if mode == "2d":
                _render_2d_camera_axis(
                    ax, dataset, segment_id, timestamp, camera, edgecolor=edgecolor
                )
            else:
                assert boxes_3d is not None and classes_3d is not None
                _render_3d_camera_axis(
                    ax, dataset, segment_id, timestamp, camera, boxes_3d, classes_3d, n_rear
                )


def plot_camera_grid_2d_boxes(
    dataset: WaymoDataset,
    segment_id: str,
    timestamp: int,
    *,
    figsize: tuple[float, float] = (18, 10),
    edgecolor: str = "lime",
) -> Figure:
    """
    One figure: all five ring cameras with ``camera_box`` xyxy overlays.

    Waymo has no rear-facing camera; SIDE_* covers the flanks, not straight
    behind ego (negative vehicle-x).
    """
    nrows, ncols = len(_CAMERA_GRID), len(_CAMERA_GRID[0])
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    _fill_camera_grid(axes, dataset, segment_id, timestamp, "2d", edgecolor=edgecolor)
    fig.suptitle(
        f"2D camera_box @ ts={timestamp}",
        y=1.01,
    )
    fig.tight_layout()
    return fig


def plot_camera_grid_2d_and_3d_boxes(
    dataset: WaymoDataset,
    segment_id: str,
    timestamp: int,
    *,
    figsize: tuple[float, float] = (18, 18),
    edgecolor: str = "lime",
) -> Figure:
    """One figure: row 1 = 2D ``camera_box``, row 2 = projected 3D ``lidar_box``."""
    labels = dataset.get_3d_labels(segment_id, timestamp)
    boxes = labels["boxes"]
    classes = labels["classes"]
    n_rear = count_boxes_behind_ego(boxes)

    fig = plt.figure(figsize=figsize)
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.12)
    gs_2d = outer[0].subgridspec(2, 3)
    gs_3d = outer[1].subgridspec(2, 3)

    axes_2d = np.array(
        [[fig.add_subplot(gs_2d[r, c]) for c in range(3)] for r in range(2)]
    )
    axes_3d = np.array(
        [[fig.add_subplot(gs_3d[r, c]) for c in range(3)] for r in range(2)]
    )

    _fill_camera_grid(axes_2d, dataset, segment_id, timestamp, "2d", edgecolor=edgecolor)
    _fill_camera_grid(
        axes_3d,
        dataset,
        segment_id,
        timestamp,
        "3d",
        boxes_3d=boxes,
        classes_3d=classes,
        n_rear=n_rear,
    )

    fig.text(0.5, 0.995, f"2D camera_box @ ts={timestamp}", ha="center", fontsize=13)
    fig.text(
        0.5,
        0.498,
        f"3D lidar_box projected @ ts={timestamp}",
        ha="center",
        fontsize=13,
    )
    fig.subplots_adjust(top=0.96, bottom=0.02, hspace=0.28)
    return fig


def draw_projected_3d_boxes(
    ax: Axes,
    boxes: np.ndarray,
    classes: np.ndarray,
    calibration: dict[str, object],
    *,
    linewidth: float = 1.4,
) -> int:
    """Draw lidar_box wireframes projected into one camera. Returns box count drawn."""
    drawn = 0
    for box, cls in zip(boxes, classes):
        segs = box_edges_in_image(box, calibration)
        if not segs:
            continue
        color = color_for_class(int(cls))
        for (u0, v0), (u1, v1) in segs:
            ax.plot([u0, u1], [v0, v1], color=color, linewidth=linewidth, alpha=0.95)
        drawn += 1
    return drawn


def plot_camera_grid_projected_3d_boxes(
    dataset: WaymoDataset,
    segment_id: str,
    timestamp: int,
    *,
    figsize: tuple[float, float] = (18, 10),
) -> Figure:
    """
    Same 2×3 layout as :func:`plot_camera_grid_2d_boxes`.

    Five cameras show projected ``lidar_box`` wireframes (if any). The rear slot
    lists how many 3D boxes lie behind ego (``cx < 0``); there is no rear camera.
    """
    labels = dataset.get_3d_labels(segment_id, timestamp)
    boxes, classes = labels["boxes"], labels["classes"]
    n_rear = count_boxes_behind_ego(boxes)

    nrows, ncols = len(_CAMERA_GRID), len(_CAMERA_GRID[0])
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    _fill_camera_grid(
        axes, dataset, segment_id, timestamp, "3d", boxes_3d=boxes, classes_3d=classes, n_rear=n_rear
    )
    fig.suptitle(f"3D lidar_box projected @ ts={timestamp}", y=1.01)
    fig.tight_layout()
    return fig


def plot_cameras_with_projected_3d_boxes(
    dataset: WaymoDataset,
    segment_id: str,
    timestamp: int,
    *,
    figsize: tuple[float, float] = (18, 10),
) -> Figure:
    """Alias for the full 5-camera grid (2×3 layout with rear slot)."""
    return plot_camera_grid_projected_3d_boxes(
        dataset, segment_id, timestamp, figsize=figsize
    )