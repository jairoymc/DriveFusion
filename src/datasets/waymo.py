"""Waymo dataset loader."""

from __future__ import annotations

import bisect
import io
from pathlib import Path
from enum import IntEnum
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from datasets.frame import Frame
import pyarrow as pa
import pyarrow.compute as pc
from dataclasses import dataclass, field



TS_COL = "key.frame_timestamp_micros" # frame timestamp column
CAM_COL = "key.camera_name" # camera name column
IMAGE_COL = "[CameraImageComponent].image" # image column
BOX_CX_COL = "[CameraBoxComponent].box.center.x"
BOX_CY_COL = "[CameraBoxComponent].box.center.y"
BOX_SX_COL = "[CameraBoxComponent].box.size.x"
BOX_SY_COL = "[CameraBoxComponent].box.size.y"
BOX_TYPE_COL = "[CameraBoxComponent].type"
CAM_OBJECT_ID_COL = "key.camera_object_id"
BOX_COLS = (BOX_CX_COL, BOX_CY_COL, BOX_SX_COL, BOX_SY_COL)
CAL_FU_COL = "[CameraCalibrationComponent].intrinsic.f_u"
CAL_FV_COL = "[CameraCalibrationComponent].intrinsic.f_v"
CAL_CU_COL = "[CameraCalibrationComponent].intrinsic.c_u"
CAL_CV_COL = "[CameraCalibrationComponent].intrinsic.c_v"
CAL_K1_COL = "[CameraCalibrationComponent].intrinsic.k1"
CAL_K2_COL = "[CameraCalibrationComponent].intrinsic.k2"
CAL_P1_COL = "[CameraCalibrationComponent].intrinsic.p1"
CAL_P2_COL = "[CameraCalibrationComponent].intrinsic.p2"
CAL_K3_COL = "[CameraCalibrationComponent].intrinsic.k3"
CAL_EXTRINSIC_COL = "[CameraCalibrationComponent].extrinsic.transform"
CAL_WIDTH_COL = "[CameraCalibrationComponent].width"
CAL_HEIGHT_COL = "[CameraCalibrationComponent].height"
CAL_ROLLING_SHUTTER_COL = "[CameraCalibrationComponent].rolling_shutter_direction"
CAL_COLS = (
    CAL_FU_COL,
    CAL_FV_COL,
    CAL_CU_COL,
    CAL_CV_COL,
    CAL_K1_COL,
    CAL_K2_COL,
    CAL_P1_COL,
    CAL_P2_COL,
    CAL_K3_COL,
    CAL_EXTRINSIC_COL,
    CAL_WIDTH_COL,
    CAL_HEIGHT_COL,
    CAL_ROLLING_SHUTTER_COL,
)

LIDAR_COL = "key.laser_name"
LIDAR_RANGE_VALUES_COLS = {
    1: "[LiDARComponent].range_image_return1.values",
    2: "[LiDARComponent].range_image_return2.values",
}
LIDAR_RANGE_SHAPE_COLS = {
    1: "[LiDARComponent].range_image_return1.shape",
    2: "[LiDARComponent].range_image_return2.shape",
}
LIDAR_CAL_EXTRINSIC_COL = "[LiDARCalibrationComponent].extrinsic.transform"
LIDAR_CAL_BEAM_MIN_COL = "[LiDARCalibrationComponent].beam_inclination.min"
LIDAR_CAL_BEAM_MAX_COL = "[LiDARCalibrationComponent].beam_inclination.max"
LIDAR_CAL_BEAM_VALUES_COL = "[LiDARCalibrationComponent].beam_inclination.values"
LIDAR_CAL_COLS = (
    LIDAR_CAL_EXTRINSIC_COL,
    LIDAR_CAL_BEAM_MIN_COL,
    LIDAR_CAL_BEAM_MAX_COL,
    LIDAR_CAL_BEAM_VALUES_COL,
)
LIDAR_POSE_VALUES_COL = "[LiDARPoseComponent].range_image_return1.values"
LIDAR_POSE_SHAPE_COL = "[LiDARPoseComponent].range_image_return1.shape"
VEHICLE_POSE_COL = "[VehiclePoseComponent].world_from_vehicle.transform"
LIDAR_BOX_CX_COL = "[LiDARBoxComponent].box.center.x"
LIDAR_BOX_CY_COL = "[LiDARBoxComponent].box.center.y"
LIDAR_BOX_CZ_COL = "[LiDARBoxComponent].box.center.z"
LIDAR_BOX_SX_COL = "[LiDARBoxComponent].box.size.x"
LIDAR_BOX_SY_COL = "[LiDARBoxComponent].box.size.y"
LIDAR_BOX_SZ_COL = "[LiDARBoxComponent].box.size.z"
LIDAR_BOX_HEADING_COL = "[LiDARBoxComponent].box.heading"
LIDAR_BOX_TYPE_COL = "[LiDARBoxComponent].type"
LIDAR_OBJECT_ID_COL = "key.laser_object_id"
LIDAR_BOX_SPEED_X_COL = "[LiDARBoxComponent].speed.x"
LIDAR_BOX_SPEED_Y_COL = "[LiDARBoxComponent].speed.y"
LIDAR_BOX_SPEED_Z_COL = "[LiDARBoxComponent].speed.z"
LIDAR_BOX_SPEED_COLS = (
    LIDAR_BOX_SPEED_X_COL,
    LIDAR_BOX_SPEED_Y_COL,
    LIDAR_BOX_SPEED_Z_COL,
)
LIDAR_BOX_COLS = (
    LIDAR_BOX_CX_COL,
    LIDAR_BOX_CY_COL,
    LIDAR_BOX_CZ_COL,
    LIDAR_BOX_SX_COL,
    LIDAR_BOX_SY_COL,
    LIDAR_BOX_SZ_COL,
    LIDAR_BOX_HEADING_COL,
)


def _frame_filter(frame_timestamp_micros: int) -> list[tuple[str, str, int]]:
    return [(TS_COL, "=", frame_timestamp_micros)]


def _camera_filter(camera: CameraName) -> list[tuple[str, str, int]]:
    return [(CAM_COL, "=", camera.value)]


def _frame_camera_filters(
    frame_timestamp_micros: int, camera: CameraName
) -> list[tuple[str, str, int]]:
    return [
        (TS_COL, "=", frame_timestamp_micros),
        (CAM_COL, "=", camera.value),
    ]

def _lidar_filter(lidar: LidarName) -> list[tuple[str, str, int]]:
    return [(LIDAR_COL, "=", lidar.value)]


def _frame_lidar_filters(
    frame_timestamp_micros: int, lidar: LidarName
) -> list[tuple[str, str, int]]:
    return [
        (TS_COL, "=", frame_timestamp_micros),
        (LIDAR_COL, "=", lidar.value),
    ]


def _apply_row_filters(
    table: pa.Table, filters: list[tuple[str, str, object]]
) -> pa.Table:
    """Same ``(column, op, value)`` triples as parquet ``filters``; equality only."""
    if not filters:
        return table
    mask = None
    for col, op, val in filters:
        if op != "=":
            raise ValueError(f"unsupported filter op {op!r}")
        term = pc.equal(table[col], val)
        mask = term if mask is None else pc.and_(mask, term)
    return table.filter(mask)


# Waymo CameraName enum
class CameraName(IntEnum):
    FRONT = 1
    FRONT_LEFT = 2
    FRONT_RIGHT = 3
    SIDE_LEFT = 4
    SIDE_RIGHT = 5

class LidarName(IntEnum):
    TOP = 1
    FRONT = 2
    SIDE_LEFT = 3
    SIDE_RIGHT = 4
    REAR = 5


class BoxClass(IntEnum):
    """``Label.Type`` in Waymo protos (shared by camera_box and lidar_box)."""

    UNKNOWN = 0
    VEHICLE = 1
    PEDESTRIAN = 2
    SIGN = 3
    CYCLIST = 4


@dataclass
class _SegmentCache:
    """Per-segment in-memory cache (tables and derived indexes)."""

    timestamps: list[int] | None = None
    tables: dict[str, pa.Table] = field(default_factory=dict)
    parquet_files: dict[str, pq.ParquetFile] = field(default_factory=dict)

class WaymoDataset:
    def __init__(self, root: Path | str, *, max_segments: int = 2) -> None:
        self.root = Path(root)
        self._cache: dict[str, _SegmentCache] = {}
        self._max_segments = max_segments

    def _segment(self, segment_id: str) -> _SegmentCache:
        """
        Get the segment cache for a segment.
        If the segment is not in the cache, create a new cache and add it to the cache.
        If the cache is full, remove the oldest segment from the cache.
        """
        if segment_id not in self._cache:
            if len(self._cache) >= self._max_segments:
                self._cache.pop(next(iter(self._cache)))
            self._cache[segment_id] = _SegmentCache()
        return self._cache[segment_id]
    
    def _table(self, segment_id: str, component: str, *, columns: list[str] | None = None) -> pa.Table:
        """
        Get the table for a component in a segment.
        If the table is not in the cache, read the table from the parquet file and add it to the cache.
        If the table is in the cache, return the cached table.
        """
        seg = self._segment(segment_id)
        key = component if columns is None else f"{component}:{','.join(columns)}"
        if key not in seg.tables:
            path = self._component_path(component, segment_id)
            seg.tables[key] = pq.read_table(path, columns=columns)
        return seg.tables[key]

    def get_camera_names(self) -> list[CameraName]:
        """All Waymo cameras (stable order)."""
        return list(CameraName)

    def get_lidar_names(self) -> list[LidarName]:
        """All Waymo lidar sensors (stable order)."""
        return list(LidarName)

    def get_segment_ids(self) -> list[str]:
        """Segment stems from ``{root}/camera_image/*.parquet``."""
        target_folder = self.root / "camera_image"
        if not target_folder.is_dir():
            raise FileNotFoundError(f"Target folder {target_folder} not found")
        return sorted(path.stem for path in target_folder.glob("*.parquet"))

    def _component_path(self, component_name: str, segment_id: str) -> Path:
        path = self.root / component_name / f"{segment_id}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Segment {segment_id} not found at {path}")
        return path

    def get_timestamps(self, segment_id: str) -> list[int]:
        """Distinct frame timestamps in the segment (~10 Hz, one per lidar frame)."""
        seg = self._segment(segment_id)
        if seg.timestamps is not None:
            return seg.timestamps
        table = self._table(segment_id, "camera_image", columns=[TS_COL])
        seg.timestamps = sorted({int(t) for t in table.column(TS_COL).to_pylist()})
        return seg.timestamps

    def get_camera_image(
        self,
        segment_id: str,
        frame_timestamp_micros: int,
        *,
        camera: CameraName = CameraName.FRONT,
    ) -> np.ndarray:
        """
        Decode one JPEG row to RGB uint8, shape (H, W, 3).

        Each segment parquet has one row per (timestamp, camera); five cameras per frame.
        """
        table = pq.read_table(
            self._component_path("camera_image", segment_id),
            columns=[IMAGE_COL],
            filters=_frame_camera_filters(frame_timestamp_micros, camera),
        )
        if table.num_rows == 0:
            raise ValueError(
                f"No camera_image row for segment={segment_id!r}, "
                f"ts={frame_timestamp_micros}, camera={camera.name}"
            )
        if table.num_rows > 1:
            raise ValueError(
                f"Multiple rows for segment={segment_id!r}, "
                f"ts={frame_timestamp_micros}, camera={camera.name}"
            )

        jpeg_bytes: bytes = table.column(IMAGE_COL)[0].as_py()
        image = Image.open(io.BytesIO(jpeg_bytes)) # convert the bytes to a PIL image
        return np.asarray(image.convert("RGB"), dtype=np.uint8) # convert the PIL image to a numpy array

    def get_2d_labels(
        self,
        segment_id: str,
        frame_timestamp_micros: int,
        *,
        camera: CameraName = CameraName.FRONT,
    ) -> dict[str, object]:
        """
        2D ``camera_box`` rows for one (timestamp, camera).

        Returns ``boxes`` ``(N, 4)`` xyxy pixels, ``classes`` ``(N,)`` int
        (see ``BoxClass``), and ``object_ids`` length-``N`` strings
        (``key.camera_object_id``; camera-specific track id).
        """
        table = _apply_row_filters(
            self._table(segment_id, "camera_box"),
            _frame_camera_filters(frame_timestamp_micros, camera),
        )
        n = table.num_rows
        if n == 0:
            return {
                "boxes": np.zeros((0, 4), dtype=np.float64),
                "classes": np.zeros((0,), dtype=np.int8),
                "object_ids": [],
            }

        cx = np.asarray(table.column(BOX_CX_COL).to_numpy(), dtype=np.float64)
        cy = np.asarray(table.column(BOX_CY_COL).to_numpy(), dtype=np.float64)
        sx = np.asarray(table.column(BOX_SX_COL).to_numpy(), dtype=np.float64)
        sy = np.asarray(table.column(BOX_SY_COL).to_numpy(), dtype=np.float64)
        half_x = sx * 0.5
        half_y = sy * 0.5
        boxes = np.column_stack((cx - half_x, cy - half_y, cx + half_x, cy + half_y))
        classes = np.asarray(table.column(BOX_TYPE_COL).to_numpy(), dtype=np.int8)
        object_ids = table.column(CAM_OBJECT_ID_COL).to_pylist()
        return {"boxes": boxes, "classes": classes, "object_ids": object_ids}

    def get_2d_boxes(
        self,
        segment_id: str,
        frame_timestamp_micros: int,
        *,
        camera: CameraName = CameraName.FRONT,
    ) -> np.ndarray:
        """xyxy pixel boxes only; use :meth:`get_2d_labels` for class and ids."""
        return self.get_2d_labels(
            segment_id, frame_timestamp_micros, camera=camera
        )["boxes"]
    
    def get_camera_calibration(
        self, segment_id: str, *, camera: CameraName
    ) -> dict[str, object]:
        """
        Intrinsics / extrinsics from ``camera_calibration`` (one row per camera per segment).

        Not time-varying in v2: same calibration for every frame. No timestamp argument.
        
        Returns:
            dict[str, object]: Camera calibration dictionary with the following keys:
                - camera: CameraName
                - width: int
                - height: int
                - rolling_shutter_direction: int
                - intrinsic: dict[str, float]
                - extrinsic_4x4: np.ndarray[float, shape=(4, 4)]
        """
        table = _apply_row_filters(
            self._table(segment_id, "camera_calibration"),
            _camera_filter(camera),
        )
        if table.num_rows == 0:
            raise ValueError(
                f"No camera_calibration for segment={segment_id!r}, camera={camera.name}"
            )
        if table.num_rows > 1:
            raise ValueError(
                f"Multiple calibration rows for segment={segment_id!r}, camera={camera.name}"
            )

        def scalar(col: str) -> float | int:
            return table.column(col)[0].as_py()

        extrinsic = np.asarray(table.column(CAL_EXTRINSIC_COL)[0].as_py(), dtype=np.float64)
        return {
            "camera": camera,
            "width": int(scalar(CAL_WIDTH_COL)),
            "height": int(scalar(CAL_HEIGHT_COL)),
            "rolling_shutter_direction": int(scalar(CAL_ROLLING_SHUTTER_COL)),
            "intrinsic": {
                "f_u": float(scalar(CAL_FU_COL)),
                "f_v": float(scalar(CAL_FV_COL)),
                "c_u": float(scalar(CAL_CU_COL)),
                "c_v": float(scalar(CAL_CV_COL)),
                "k1": float(scalar(CAL_K1_COL)),
                "k2": float(scalar(CAL_K2_COL)),
                "p1": float(scalar(CAL_P1_COL)),
                "p2": float(scalar(CAL_P2_COL)),
                "k3": float(scalar(CAL_K3_COL)),
            },
            "extrinsic_4x4": extrinsic.reshape(4, 4),
        }

    def get_lidar_range_image(
        self,
        segment_id: str,
        frame_timestamp_micros: int,
        *,
        lidar: LidarName = LidarName.TOP,
        return_index: int = 1,
    ) -> np.ndarray:
        """
        Range image tensor from ``lidar`` for one (timestamp, laser).

        Returns ``float32`` array shaped ``(H, W, 4)`` — channels are range (m),
        intensity, elongation, and no-return flag (Waymo ``LiDARComponent`` layout).
        """
        if return_index not in LIDAR_RANGE_VALUES_COLS:
            raise ValueError("return_index must be 1 or 2")

        values_col = LIDAR_RANGE_VALUES_COLS[return_index]
        shape_col = LIDAR_RANGE_SHAPE_COLS[return_index]
        table = pq.read_table(
            self._component_path("lidar", segment_id),
            columns=[values_col, shape_col],
            filters=_frame_lidar_filters(frame_timestamp_micros, lidar),
        )
        if table.num_rows == 0:
            raise ValueError(
                f"No lidar row for segment={segment_id!r}, "
                f"ts={frame_timestamp_micros}, lidar={lidar.name}, "
                f"return_index={return_index}"
            )
        if table.num_rows > 1:
            raise ValueError(
                f"Multiple lidar rows for segment={segment_id!r}, "
                f"ts={frame_timestamp_micros}, lidar={lidar.name}"
            )

        shape = table.column(shape_col)[0].as_py()
        flat = table.column(values_col)[0].as_py()
        return np.asarray(flat, dtype=np.float32).reshape(shape)

    def get_lidar_calibration(
        self,
        segment_id: str,
        *,
        lidar: LidarName = LidarName.TOP,
    ) -> dict[str, object]:
        """
        Extrinsics and beam inclinations from ``lidar_calibration`` (one row per laser).

        Static for the whole segment — no timestamp argument.
        """
        table = _apply_row_filters(
            self._table(segment_id, "lidar_calibration"),
            _lidar_filter(lidar),
        )
        if table.num_rows == 0:
            raise ValueError(
                f"No lidar_calibration for segment={segment_id!r}, lidar={lidar.name}"
            )
        if table.num_rows > 1:
            raise ValueError(
                f"Multiple lidar_calibration rows for segment={segment_id!r}, "
                f"lidar={lidar.name}"
            )

        extrinsic = np.asarray(
            table.column(LIDAR_CAL_EXTRINSIC_COL)[0].as_py(), dtype=np.float64
        )
        beam_values = np.asarray(
            table.column(LIDAR_CAL_BEAM_VALUES_COL)[0].as_py(), dtype=np.float64
        )
        return {
            "lidar": lidar,
            "extrinsic_4x4": extrinsic.reshape(4, 4),
            "beam_inclination": {
                "min": float(table.column(LIDAR_CAL_BEAM_MIN_COL)[0].as_py()),
                "max": float(table.column(LIDAR_CAL_BEAM_MAX_COL)[0].as_py()),
                "values": beam_values,
            },
        }

    def get_vehicle_pose(
        self, segment_id: str, frame_timestamp_micros: int
    ) -> np.ndarray:
        """
        ``world_from_vehicle`` transform for one frame (~10 Hz).

        Returns ``float64`` array with shape ``(4, 4)``.
        """
        table = _apply_row_filters(
            self._table(segment_id, "vehicle_pose"),
            _frame_filter(frame_timestamp_micros),
        )
        if table.num_rows == 0:
            raise ValueError(
                f"No vehicle_pose for segment={segment_id!r}, ts={frame_timestamp_micros}"
            )
        if table.num_rows > 1:
            raise ValueError(
                f"Multiple vehicle_pose rows for segment={segment_id!r}, "
                f"ts={frame_timestamp_micros}"
            )
        flat = table.column(VEHICLE_POSE_COL)[0].as_py()
        return np.asarray(flat, dtype=np.float64).reshape(4, 4)

    def get_lidar_pose_range_image(
        self,
        segment_id: str,
        frame_timestamp_micros: int,
        *,
        lidar: LidarName = LidarName.TOP,
    ) -> np.ndarray:
        """
        Per-pixel LiDAR poses from ``lidar_pose`` (return-1 layout).

        Shape ``(H, W, 6)`` matches the corresponding range image for ``lidar``.
        In v2 training exports this table is populated for **TOP** only (one row per frame).
        """
        table = pq.read_table(
            self._component_path("lidar_pose", segment_id),
            columns=[LIDAR_POSE_VALUES_COL, LIDAR_POSE_SHAPE_COL],
            filters=_frame_lidar_filters(frame_timestamp_micros, lidar),
        )
        if table.num_rows == 0:
            raise ValueError(
                f"No lidar_pose for segment={segment_id!r}, "
                f"ts={frame_timestamp_micros}, lidar={lidar.name}"
            )
        if table.num_rows > 1:
            raise ValueError(
                f"Multiple lidar_pose rows for segment={segment_id!r}, "
                f"ts={frame_timestamp_micros}, lidar={lidar.name}"
            )

        shape = table.column(LIDAR_POSE_SHAPE_COL)[0].as_py()
        flat = table.column(LIDAR_POSE_VALUES_COL)[0].as_py()
        return np.asarray(flat, dtype=np.float32).reshape(shape)
    
    def get_3d_labels(
        self,
        segment_id: str,
        frame_timestamp_micros: int,
    ) -> dict[str, object]:
        """
        3D ``lidar_box`` rows for one frame (~10 Hz).

        Returns ``boxes`` ``(N, 7)`` in the vehicle frame, ``classes`` ``(N,)``
        int (see ``BoxClass``), ``object_ids`` length-``N`` strings
        (``key.laser_object_id``; segment-level laser track id), and
        ``velocities`` ``(N, 3)`` m/s in the **global** ENU frame (same row order).

        Rotate into the vehicle frame with ``vehicle_pose`` if needed for fusion.
        """
        table = _apply_row_filters(
            self._table(segment_id, "lidar_box"),
            _frame_filter(frame_timestamp_micros),
        )
        n = table.num_rows
        if n == 0:
            return {
                "boxes": np.zeros((0, 7), dtype=np.float64),
                "classes": np.zeros((0,), dtype=np.int8),
                "object_ids": [],
                "velocities": np.zeros((0, 3), dtype=np.float64),
            }

        geom = [table.column(c).to_numpy() for c in LIDAR_BOX_COLS]
        boxes = np.column_stack(geom).astype(np.float64, copy=False)
        classes = np.asarray(table.column(LIDAR_BOX_TYPE_COL).to_numpy(), dtype=np.int8)
        object_ids = table.column(LIDAR_OBJECT_ID_COL).to_pylist()
        speeds = [table.column(c).to_numpy() for c in LIDAR_BOX_SPEED_COLS]
        velocities = np.column_stack(speeds).astype(np.float64, copy=False)
        return {
            "boxes": boxes,
            "classes": classes,
            "object_ids": object_ids,
            "velocities": velocities,
        }

    def get_3d_boxes(
        self,
        segment_id: str,
        frame_timestamp_micros: int,
    ) -> np.ndarray:
        """7-DoF vehicle-frame boxes only; use :meth:`get_3d_labels` for class and ids."""
        return self.get_3d_labels(segment_id, frame_timestamp_micros)["boxes"]

    def get_frame(self, segment_id: str, frame_timestamp_micros: int) -> Frame:
        """Get a frame from the dataset."""
        vehicle_pose = self.get_vehicle_pose(segment_id, frame_timestamp_micros)
        labels = self.get_3d_labels(segment_id, frame_timestamp_micros)
        boxes_3d = labels["boxes"]
        class_ids = labels["classes"]
        track_ids = labels["object_ids"]
        velocities = labels["velocities"]
        cameras = {}
        lidars = {}
        for camera in CameraName:
            cameras[camera] = self.get_camera_frame(segment_id, frame_timestamp_micros, camera=camera)
        for lidar in LidarName:
            lidars[lidar] = self.get_lidar_frame(segment_id, frame_timestamp_micros, lidar=lidar)
        return Frame(
            segment_id=segment_id,
            timestamp=frame_timestamp_micros,
            vehicle_pose=vehicle_pose,
            cameras=cameras,
            lidars=lidars,
            boxes_3d=boxes_3d,
            class_ids=class_ids,
            track_ids=track_ids,
            velocities=velocities,
        )

    @staticmethod
    def _timestamps_from_end(
        timestamps: list[int],
        *,
        end_timestamp_micros: int,
        num_frames: int,
        stride: int,
    ) -> list[int]:
        """
        Up to ``num_frames`` timestamps, stepping backward from the last index
        ``<= end_timestamp_micros``.

        ``timestamps`` must be sorted ascending. Uses ``bisect`` for the end
        index — ``O(log n + num_frames)`` instead of scanning all ``n`` times.
        Returned in chronological order (oldest first).
        """
        if num_frames <= 0 or stride <= 0 or not timestamps:
            return []
        last_i = bisect.bisect_right(timestamps, end_timestamp_micros) - 1
        if last_i < 0:
            return []
        start_i = max(0, last_i - (num_frames - 1) * stride)
        return [timestamps[i] for i in range(start_i, last_i + 1, stride)]

    def get_sequence(
        self,
        segment_id: str,
        end_timestamp_micros: int,
        num_frames: int,
        stride: int = 1,
    ) -> list[Frame]:
        """
        Load ``num_frames`` frames ending at or before ``end_timestamp_micros``.

        Frames are sampled **backward** in time from that end (every ``stride``
        timestamps), then returned oldest → newest. Cached component tables
        (poses, boxes, calibrations) are read once per segment; images and lidar
        range data still use filtered parquet reads per call.
        """
        timestamps = self.get_timestamps(segment_id)
        chosen = self._timestamps_from_end(
            timestamps,
            end_timestamp_micros=end_timestamp_micros,
            num_frames=num_frames,
            stride=stride,
        )
        return [self.get_frame(segment_id, t) for t in chosen]