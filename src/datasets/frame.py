"""Load a frame from the dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from datasets.waymo import CameraName, LidarName


@dataclass
class CameraFrame:
    image: np.ndarray
    intrinsics: np.ndarray
    extrinsics: np.ndarray
    distortion: np.ndarray
    boxes_2d: np.ndarray
    pose: np.ndarray


@dataclass
class LidarFrame:
    range_image_return1: np.ndarray
    range_image_return2: np.ndarray
    extrinsics: np.ndarray
    beam_inclinations: np.ndarray
    pixel_pose: np.ndarray | None


@dataclass
class Frame:
    segment_id: str
    timestamp: int
    vehicle_pose: np.ndarray
    cameras: dict[CameraName, CameraFrame]
    lidars: dict[LidarName, LidarFrame]
    boxes_3d: np.ndarray
    class_ids: np.ndarray
    track_ids: np.ndarray
    velocities: np.ndarray