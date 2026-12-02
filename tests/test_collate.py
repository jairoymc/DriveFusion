from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("torch")
import torch
from torch.utils.data import DataLoader

from datasets.collate import collate_fn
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


def _make_sample(
    *,
    segment_id: str = "seg_a",
    timestamp: int = 1,
    n_points: int = 100,
    m_boxes: int = 3,
    with_points: bool = True,
) -> dict:
    sample = {
        "segment_id": segment_id,
        "timestamp": timestamp,
        "vehicle_pose": torch.arange(16, dtype=torch.float64).reshape(4, 4),
        "boxes_3d": torch.randn(m_boxes, 7, dtype=torch.float32),
        "class_ids": torch.arange(m_boxes, dtype=torch.long),
        "velocities": torch.randn(m_boxes, 3, dtype=torch.float32),
    }
    if with_points:
        sample["points"] = torch.randn(n_points, 4, dtype=torch.float32)
    return sample


def test_collate_batches_metadata_and_stacked_poses():
    samples = [
        _make_sample(segment_id="seg_a", timestamp=10, n_points=50, m_boxes=2),
        _make_sample(segment_id="seg_b", timestamp=20, n_points=80, m_boxes=5),
    ]
    batch = collate_fn(samples)

    assert batch["batch_size"] == 2
    assert batch["segment_id"] == ["seg_a", "seg_b"]
    assert batch["timestamp"].tolist() == [10, 20]
    assert batch["timestamp"].dtype == torch.long

    assert batch["vehicle_pose"].shape == (2, 4, 4)
    assert batch["vehicle_pose"].dtype == torch.float64
    assert torch.equal(batch["vehicle_pose"][0], samples[0]["vehicle_pose"])


def test_collate_keeps_variable_size_labels_and_points_as_lists():
    samples = [
        _make_sample(n_points=40, m_boxes=1),
        _make_sample(n_points=90, m_boxes=4),
    ]
    batch = collate_fn(samples)

    assert len(batch["boxes_3d"]) == 2
    assert batch["boxes_3d"][0].shape == (1, 7)
    assert batch["boxes_3d"][1].shape == (4, 7)
    assert batch["class_ids"][0].shape == (1,)
    assert batch["velocities"][1].shape == (4, 3)

    assert len(batch["points"]) == 2
    assert batch["points"][0].shape == (40, 4)
    assert batch["points"][1].shape == (90, 4)
    assert batch["points"][0].dtype == torch.float32


def test_collate_empty_labels_per_sample():
    samples = [
        _make_sample(m_boxes=0, n_points=10),
        _make_sample(m_boxes=2, n_points=20),
    ]
    batch = collate_fn(samples)

    assert batch["boxes_3d"][0].shape == (0, 7)
    assert batch["class_ids"][0].shape == (0,)
    assert batch["velocities"][0].shape == (0, 3)


def test_collate_omits_points_when_first_sample_has_none():
    samples = [
        _make_sample(with_points=False, m_boxes=1),
        _make_sample(with_points=True, n_points=5, m_boxes=1),
    ]
    batch = collate_fn(samples)

    assert "points" not in batch


def test_dataloader_uses_collate_on_real_dataset():
    if not _SAMPLE_PARQUET.is_file():
        pytest.skip("Waymo sample segment not present")

    base = WaymoDataset(_SAMPLE_PARQUET.parents[1])
    ds = WaymoTorchDataset(
        base,
        segment_ids=[_SAMPLE_SEGMENT],
        lidar_names=(LidarName.TOP,),
        sample_stride=10,
    )
    if len(ds) < 2:
        pytest.skip("Need at least two frames for batching")

    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_fn)
    batch = next(iter(loader))

    assert batch["batch_size"] == 2
    assert len(batch["segment_id"]) == 2
    assert batch["vehicle_pose"].shape[0] == 2
    assert len(batch["points"]) == 2
    assert batch["points"][0].shape[1] == 4
    assert batch["points"][0].shape[0] > 0
    assert len(batch["boxes_3d"]) == 2