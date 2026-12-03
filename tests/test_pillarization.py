import pytest

pytest.importorskip("torch")
import torch

from geometry.bev_grid import BEVGridConfig
from models.encoders.lidar.pillarization import Pillarization

K = 3


@pytest.fixture
def pillarizer() -> Pillarization:
    grid = BEVGridConfig(
        x_range=(0.0, 4.0),
        y_range=(0.0, 4.0),
        z_range=(-1.0, 1.0),
        resolution=(1.0, 1.0),
    )
    return Pillarization(grid, max_points_per_pillar=K)


def _stack(
    pillarizer: Pillarization,
    points: torch.Tensor,
    coords: torch.Tensor,
) -> torch.Tensor:
    pillar_coords, pillar_indices, _ = pillarizer._group_points_by_pillar(coords)
    return pillarizer._pad_points_to_pillar(points, pillar_coords, pillar_indices)


def _occupied_sorted(stacked: torch.Tensor, pillar_idx: int) -> torch.Tensor:
    rows = stacked[pillar_idx]
    occupied = rows[rows.abs().sum(dim=1) > 0]
    return occupied[torch.argsort(occupied[:, -1])]


def test_empty_point_cloud(pillarizer: Pillarization):
    points = torch.zeros((0, 4))
    coords = torch.zeros((0, 2), dtype=torch.long)
    pillar_coords, pillar_indices, counts = pillarizer._group_points_by_pillar(coords)

    assert pillar_coords.shape == (0, 2)
    assert counts.numel() == 0

    stacked = pillarizer._pad_points_to_pillar(points, pillar_coords, pillar_indices)
    assert stacked.shape == (0, K, 4)


def test_pillar_fewer_than_k_points(pillarizer: Pillarization):
    points = torch.tensor([[0.1, 0.1, 0.0, 9.0]])
    coords = torch.tensor([[0, 0]])
    stacked = _stack(pillarizer, points, coords)

    assert stacked.shape == (1, K, 4)
    assert torch.allclose(stacked[0, 0], points[0])
    assert stacked[0, 1:].abs().sum() == 0


def test_pillar_exactly_k_points(pillarizer: Pillarization):
    points = torch.tensor(
        [
            [0.1, 0.1, 0.0, 1.0],
            [0.2, 0.2, 0.0, 2.0],
            [0.3, 0.3, 0.0, 3.0],
        ]
    )
    coords = torch.tensor([[0, 0], [0, 0], [0, 0]])
    stacked = _stack(pillarizer, points, coords)

    assert stacked.shape == (1, K, 4)
    assert torch.allclose(stacked[0], points)


def test_pillar_more_than_k_points_truncated(pillarizer: Pillarization):
    points = torch.tensor(
        [
            [0.1, 0.1, 0.0, 1.0],
            [0.2, 0.2, 0.0, 2.0],
            [0.3, 0.3, 0.0, 3.0],
            [0.4, 0.4, 0.0, 4.0],
        ]
    )
    coords = torch.tensor([[0, 0], [0, 0], [0, 0], [0, 0]])
    stacked = _stack(pillarizer, points, coords)

    assert stacked.shape == (1, K, 4)
    assert torch.allclose(stacked[0], points[:K])
    assert stacked[0, K - 1, 3].item() == 3.0


def test_unsorted_pillar_indices_order_independent(pillarizer: Pillarization):
    """Points arrive interleaved across pillars; grouping must not depend on input order."""
    points_a = torch.tensor([[0.1, 0.1, 0.0, 10.0]])
    points_b = torch.tensor(
        [
            [1.1, 1.1, 0.0, 20.0],
            [1.2, 1.2, 0.0, 21.0],
        ]
    )
    points = torch.cat([points_a, points_b, points_a], dim=0)
    coords = torch.tensor([[0, 0], [1, 1], [1, 1], [0, 0]])

    stacked_sorted = _stack(pillarizer, points, coords)

    points_shuffled = points[[2, 0, 3, 1]]
    coords_shuffled = coords[[2, 0, 3, 1]]
    stacked_shuffled = _stack(pillarizer, points_shuffled, coords_shuffled)

    for pillar_idx in range(stacked_sorted.shape[0]):
        assert torch.allclose(
            _occupied_sorted(stacked_sorted, pillar_idx),
            _occupied_sorted(stacked_shuffled, pillar_idx),
        )


def test_forward_num_points_capped_at_max_per_pillar(pillarizer: Pillarization):
    points = torch.tensor(
        [
            [0.1, 0.1, 0.0, 1.0],
            [0.2, 0.2, 0.0, 2.0],
            [0.3, 0.3, 0.0, 3.0],
            [0.4, 0.4, 0.0, 4.0],
        ]
    )
    out = pillarizer(points)
    assert out["num_points"].max().item() <= K
    assert out["num_points"].tolist() == [K]


def test_preserves_point_features(pillarizer: Pillarization):
    points = torch.tensor(
        [
            [0.25, 0.75, -0.5, 0.37],
            [1.5, 2.25, 0.25, -1.125],
        ]
    )
    coords = torch.tensor([[0, 0], [1, 2]])
    stacked = _stack(pillarizer, points, coords)

    assert stacked.shape == (2, K, 4)
    assert torch.allclose(stacked[0, 0], points[0])
    assert torch.allclose(stacked[1, 0], points[1])
    assert stacked[0, 0, 3].item() == pytest.approx(0.37)
    assert stacked[1, 0, 1].item() == pytest.approx(2.25)