from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("torch")
import torch

from datasets.torch_dataset import WaymoTorchDataset
from datasets.waymo import LidarName, WaymoDataset

_SAMPLE_PARQUET = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "lidar_box"
    / "1005081002024129653_5313_150_5333_150.parquet"
)
_SAMPLE_SEGMENT = "1005081002024129653_5313_150_5333_150"
_SAMPLE_TS = 1510593600140139


@pytest.fixture
def waymo_root() -> Path:
    if not _SAMPLE_PARQUET.is_file():
        pytest.skip("Waymo sample segment not present")
    return _SAMPLE_PARQUET.parents[1]


@pytest.fixture
def base_dataset(waymo_root: Path) -> WaymoDataset:
    return WaymoDataset(waymo_root)


def _torch_ds(
    base_dataset: WaymoDataset,
    *,
    lidar_names=(LidarName.TOP,),
    sample_stride: int = 1,
) -> WaymoTorchDataset:
    return WaymoTorchDataset(
        base_dataset,
        segment_ids=[_SAMPLE_SEGMENT],
        lidar_names=lidar_names,
        sample_stride=sample_stride,
    )


def test_invalid_sample_stride():
    base = WaymoDataset(_SAMPLE_PARQUET.parents[1]) if _SAMPLE_PARQUET.is_file() else object()
    for bad in (0, -1, 1.5, "2"):
        with pytest.raises(ValueError, match="sample_stride"):
            WaymoTorchDataset(base, segment_ids=["x"], sample_stride=bad)  # type: ignore[arg-type]


def test_sample_stride_indexing(base_dataset: WaymoDataset):
    stride = 5
    ds = _torch_ds(base_dataset, sample_stride=stride)
    timestamps = base_dataset.get_timestamps(_SAMPLE_SEGMENT)
    assert len(ds) == len(timestamps[::stride])
    assert ds.samples == [(_SAMPLE_SEGMENT, t) for t in timestamps[::stride]]


@patch("datasets.torch_dataset.compensate_motion", wraps=__import__("geometry.lidar", fromlist=["compensate_motion"]).compensate_motion)
def test_top_only_runs_motion_compensation(mock_comp, base_dataset: WaymoDataset):
    ds = _torch_ds(base_dataset, lidar_names=(LidarName.TOP,))
    sample = ds[0]
    mock_comp.assert_called_once()
    points = sample["points"]
    assert points.ndim == 2 and points.shape[1] == 4
    assert points.shape[0] > 0
    assert torch.isfinite(points).all()


@patch("datasets.torch_dataset.compensate_motion")
def test_front_only_skips_motion_compensation(mock_comp, base_dataset: WaymoDataset):
    ds = _torch_ds(base_dataset, lidar_names=(LidarName.FRONT,))
    sample = ds[0]
    mock_comp.assert_not_called()
    points = sample["points"]
    assert points.shape[1] == 4
    assert points.shape[0] > 0
    assert torch.isfinite(points).all()


def test_front_only_short_range_sensor(base_dataset: WaymoDataset):
    """FRONT range image resolution differs from TOP; conversion still yields XYZI."""
    ds_top = _torch_ds(base_dataset, lidar_names=(LidarName.TOP,))
    ds_front = _torch_ds(base_dataset, lidar_names=(LidarName.FRONT,))
    n_top = ds_top[0]["points"].shape[0]
    n_front = ds_front[0]["points"].shape[0]
    assert n_front > 0
    assert n_front != n_top


def test_all_five_lidars_concatenation(base_dataset: WaymoDataset):
    names = tuple(LidarName)
    counts = []
    for name in names:
        ds_one = _torch_ds(base_dataset, lidar_names=(name,))
        counts.append(ds_one[0]["points"].shape[0])

    ds_all = _torch_ds(base_dataset, lidar_names=names)
    merged = ds_all[0]["points"]
    assert merged.shape[0] == sum(counts)
    assert merged.shape[1] == 4
    assert torch.isfinite(merged).all()


def test_frame_with_no_objects_empty_label_shapes(base_dataset: WaymoDataset):
    timestamps = base_dataset.get_timestamps(_SAMPLE_SEGMENT)
    empty_ts = None
    for ts in timestamps[::10]:
        labels = base_dataset.get_3d_labels(_SAMPLE_SEGMENT, ts)
        if labels["boxes"].shape[0] == 0:
            empty_ts = ts
            break

    if empty_ts is None:
        pytest.skip("No empty-label frame in sample segment")

    ds = _torch_ds(base_dataset)
    idx = ds.samples.index((_SAMPLE_SEGMENT, empty_ts))
    sample = ds[idx]

    assert sample["boxes_3d"].shape == (0, 7)
    assert sample["class_ids"].shape == (0,)
    assert sample["velocities"].shape == (0, 3)
    assert sample["points"].shape[0] > 0