import pytest

pytest.importorskip("torch")
import torch

from geometry.bev_grid import BEVGridConfig
from models.encoders.lidar.scatter import BEVScatter


def test_bev_scatter():
    grid = BEVGridConfig()
    scatter = BEVScatter(grid)

    pillar_coords = torch.tensor(
        [
            [10, 20],
            [30, 40],
            [50, 60],
        ]
    )

    pillar_features = torch.randn(3, 32, requires_grad=True)

    bev = scatter(pillar_coords, pillar_features)

    assert bev.shape == (32, 200, 200)

    assert torch.allclose(bev[:, 20, 10], pillar_features[0])
    assert torch.allclose(bev[:, 40, 30], pillar_features[1])
    assert torch.allclose(bev[:, 60, 50], pillar_features[2])

    assert torch.all(bev[:, 0, 0] == 0)

    bev.sum().backward()

    assert torch.allclose(pillar_features.grad, torch.ones_like(pillar_features))