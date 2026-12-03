import pytest

pytest.importorskip("torch")
import torch

from geometry.bev_grid import BEVGridConfig
from models.encoders.lidar.pillar_encoder import PillarFeatureNet


def test_positional_encoding_shape_and_padded_slots_zero():
    grid = BEVGridConfig(
        x_range=(0.0, 2.0),
        y_range=(0.0, 2.0),
        z_range=(-1.0, 1.0),
        resolution=(1.0, 1.0),
    )
    pfn = PillarFeatureNet(grid)

    # One pillar at (ix=0, iy=0) → center (0.5, 0.5); two real points, one pad slot.
    pillar_coords = torch.tensor([[0, 0]])
    pillar_points = torch.tensor(
        [
            [
                [1.0, 0.5, 0.0, 0.2],
                [0.5, 1.0, 0.0, 0.3],
                [0.0, 0.0, 0.0, 0.0],
            ]
        ]
    )
    num_points = torch.tensor([2])

    out = pfn._add_positional_encodings(pillar_coords, pillar_points, num_points)
    assert out.shape == (1, 3, 9)
    assert torch.allclose(out[0, 0, :4], pillar_points[0, 0, :4])

    assert out[0, 2, 4:].abs().sum() == 0

    mean_x = (1.0 + 0.5) / 2
    mean_y = (0.5 + 1.0) / 2
    assert out[0, 0, 4].item() == pytest.approx(1.0 - mean_x)
    assert out[0, 0, 7].item() == pytest.approx(1.0 - 0.5)
    assert out[0, 0, 8].item() == pytest.approx(0.5 - 0.5)


def test_pillar_center_uses_grid_origin_and_resolution():
    grid = BEVGridConfig(
        x_range=(-10.0, 10.0),
        y_range=(-5.0, 5.0),
        z_range=(-1.0, 1.0),
        resolution=(0.5, 0.5),
    )
    pfn = PillarFeatureNet(grid)
    centers = pfn._pillar_centers_xy(torch.tensor([[0, 0], [2, 4]]))
    assert centers[0].tolist() == pytest.approx([-9.75, -4.75])
    assert centers[1].tolist() == pytest.approx([-8.75, -2.75])