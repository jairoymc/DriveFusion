"""Encode Waymo v2 camera_image parquets to MP4 (per segment)."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import imageio
import numpy as np
import pandas as pd
from PIL import Image

# Waymo CameraName enum (v2)
CAMERA_NAMES: dict[int, str] = {
    1: "front",
    2: "front_left",
    3: "front_right",
    4: "side_left",
    5: "side_right",
}

IMAGE_COL = "[CameraImageComponent].image"
TS_COL = "key.frame_timestamp_micros"
CAM_COL = "key.camera_name"


def default_data_root() -> Path:
    """Project ``data/raw`` if present, else legacy ``~/waymo/data``."""
    project_root = Path(__file__).resolve().parents[2]
    local = project_root / "data" / "raw"
    if (local / "camera_image").is_dir():
        return local
    legacy = Path.home() / "waymo" / "data"
    return legacy


def load_camera_frames(
    parquet_path: Path,
    *,
    camera_name: int = 1,
) -> list[np.ndarray]:
    """Decode one camera, time-ordered RGB uint8 frames."""
    df = pd.read_parquet(
        parquet_path,
        columns=[TS_COL, CAM_COL, IMAGE_COL],
    )
    df = df[df[CAM_COL] == camera_name].sort_values(TS_COL)
    if df.empty:
        raise ValueError(f"No rows for camera_name={camera_name} in {parquet_path}")

    frames: list[np.ndarray] = []
    for raw in df[IMAGE_COL]:
        img = Image.open(io.BytesIO(raw))
        frames.append(np.asarray(img.convert("RGB"), dtype=np.uint8))
    return frames


def write_mp4(frames: list[np.ndarray], output_path: Path, *, fps: float) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        output_path,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
    ) as writer:
        for frame in frames:
            writer.append_data(frame)


def render_segment_video(
    parquet_path: Path,
    output_path: Path,
    *,
    camera_name: int = 1,
    fps: float = 10.0,
) -> int:
    """Write MP4; return number of frames."""
    frames = load_camera_frames(parquet_path, camera_name=camera_name)
    write_mp4(frames, output_path, fps=fps)
    return len(frames)


def default_output_path(
    parquet_path: Path,
    output_dir: Path,
    *,
    camera_name: int,
) -> Path:
    label = CAMERA_NAMES.get(camera_name, str(camera_name))
    return output_dir / f"{parquet_path.stem}_{label}.mp4"


def iter_camera_parquets(data_root: Path) -> list[Path]:
    cam_dir = data_root / "camera_image"
    if not cam_dir.is_dir():
        return []
    return sorted(cam_dir.glob("*.parquet"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Waymo camera_image parquet → MP4")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Root with camera_image/*.parquet (default: data/raw in repo)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for segment MP4 files (default: outputs/videos)",
    )
    parser.add_argument(
        "--next-to-parquet",
        action="store_true",
        help="Write each MP4 beside its camera_image parquet",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=1,
        choices=sorted(CAMERA_NAMES),
        help="key.camera_name (default 1 = FRONT)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="Playback rate (~Waymo lidar frame rate)",
    )
    parser.add_argument(
        "--all-cameras",
        action="store_true",
        help="Encode all five cameras per segment",
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        action="append",
        default=None,
        help="Single parquet path (repeatable); ignores data-root scan",
    )
    args = parser.parse_args(argv)

    data_root = args.data_root if args.data_root is not None else default_data_root()
    camera_ids = sorted(CAMERA_NAMES) if args.all_cameras else [args.camera]

    if args.parquet:
        jobs = [p.resolve() for p in args.parquet]
    else:
        jobs = iter_camera_parquets(data_root)

    if not jobs:
        raise SystemExit(f"No camera_image parquets found under {data_root}")

    default_out = Path("outputs/videos")

    for parquet_path in jobs:
        if args.next_to_parquet:
            out_base = parquet_path.parent
        else:
            out_base = args.output_dir if args.output_dir is not None else default_out
        for cam in camera_ids:
            out = default_output_path(parquet_path, out_base, camera_name=cam)
            n = render_segment_video(
                parquet_path,
                out,
                camera_name=cam,
                fps=args.fps,
            )
            print(f"Wrote {out} ({n} frames @ {args.fps} fps)")


if __name__ == "__main__":
    main()