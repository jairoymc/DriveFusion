from pathlib import Path

import numpy as np
import pytest

from datasets.waymo import WaymoDataset


def test_get_3d_labels_velocities_shape():
    root = Path(__file__).resolve().parents[1] / "data" / "raw"
    parquet = root / "lidar_box" / "1005081002024129653_5313_150_5333_150.parquet"
    if not parquet.is_file():
        pytest.skip("Waymo sample segment not present")

    dataset = WaymoDataset(root)
    sid = "1005081002024129653_5313_150_5333_150"
    ts = 1510593600140139
    labels = dataset.get_3d_labels(sid, ts)
    n = labels["boxes"].shape[0]
    assert labels["velocities"].shape == (n, 3)
    assert n > 0
    assert np.any(np.abs(labels["velocities"]) > 0.1)