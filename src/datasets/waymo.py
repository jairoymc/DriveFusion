"""Waymo dataset loader."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image

TS_COL = "key.frame_timestamp_micros"
CAM_COL = "key.camera_name"
IMAGE_COL = "[CameraImageComponent].image"

# Waymo CameraName enum (v2)
CAMERA_FRONT = 1
CAMERA_FRONT_LEFT = 2
CAMERA_FRONT_RIGHT = 3
CAMERA_SIDE_LEFT = 4
CAMERA_SIDE_RIGHT = 5


class WaymoDataset:
    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    def get_segment_ids(self) -> list[str]:
        """Segment stems from ``{root}/camera_image/*.parquet``."""
        target_folder = self.root / "camera_image"
        if not target_folder.is_dir():
            raise FileNotFoundError(f"Target folder {target_folder} not found")
        return sorted(path.stem for path in target_folder.glob("*.parquet"))

    def _camera_image_path(self, segment_id: str) -> Path:
        path = self.root / "camera_image" / f"{segment_id}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Segment {segment_id} not found at {path}")
        return path

    def get_timestamps(self, segment_id: str) -> list[int]:
        """Distinct frame timestamps in the segment (~10 Hz, one per lidar frame)."""
        table = pq.read_table(self._camera_image_path(segment_id), columns=[TS_COL])
        timestamps = table.column(TS_COL).to_pylist()
        return sorted(set(int(t) for t in timestamps))

    def get_camera_image(
        self,
        segment_id: str,
        frame_timestamp_micros: int,
        *,
        camera_name: int = CAMERA_FRONT,
    ) -> np.ndarray:
        """
        Decode one JPEG row to RGB uint8, shape (H, W, 3).

        Each segment parquet has one row per (timestamp, camera); five cameras per frame.
        """
        table = pq.read_table(
            self._camera_image_path(segment_id),
            columns=[TS_COL, CAM_COL, IMAGE_COL],
        )
        mask = pc.and_(
            pc.equal(table[TS_COL], pa.scalar(frame_timestamp_micros, type=pa.int64())),
            pc.equal(table[CAM_COL], pa.scalar(camera_name, type=pa.int8())),
        )
        subset = table.filter(mask)
        if subset.num_rows == 0:
            raise ValueError(
                f"No camera_image row for segment={segment_id!r}, "
                f"ts={frame_timestamp_micros}, camera={camera_name}"
            )
        if subset.num_rows > 1:
            raise ValueError(
                f"Multiple rows for segment={segment_id!r}, "
                f"ts={frame_timestamp_micros}, camera={camera_name}"
            )

        jpeg_bytes: bytes = subset.column(IMAGE_COL)[0].as_py() # read the first row of the image column
        image = Image.open(io.BytesIO(jpeg_bytes)) # convert the bytes to a PIL image
        return np.asarray(image.convert("RGB"), dtype=np.uint8) # convert the PIL image to a numpy array