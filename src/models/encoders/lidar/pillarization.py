import torch
import torch.nn as nn
from geometry.bev_grid import BEVGridConfig


class Pillarization(nn.Module):
    def __init__(
        self, 
        grid: BEVGridConfig,
        max_points_per_pillar: int = 32,
    ):

        # Initialize the parent class (nn.Module) in order to use the nn.Module methods
        super().__init__()

        if max_points_per_pillar < 1:
            raise ValueError("max_points_per_pillar must be at least 1")

        self.grid = grid
        self.max_points_per_pillar = max_points_per_pillar

    def _filter_points(self, points):
        """ Only keep points that are within the grid bounds and have finite values """
        x_min, x_max = self.grid.x_range
        y_min, y_max = self.grid.y_range
        z_min, z_max = self.grid.z_range

        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]

        valid_mask = (
            (x >= x_min) & (x < x_max)
            & (y >= y_min) & (y < y_max)
            & (z >= z_min) & (z < z_max)
            & torch.isfinite(points).all(dim=1) # Check if all values are finite
        )

        return points[valid_mask]

    def _compute_pillar_coordinates(self, points):
        """ Compute the pillar coordinates from the points """
        x_min = self.grid.x_range[0]
        y_min = self.grid.y_range[0]

        dx, dy = self.grid.resolution

        ix = torch.floor((points[:, 0] - x_min) / dx).long()
        iy = torch.floor((points[:, 1] - y_min) / dy).long()

        coords = torch.stack([ix, iy], dim=1)

        return coords

    def _group_points_by_pillar(self, coords):
        """
        Group the points by pillar 

        Args:
            coords: The coordinates of the points (N, 2)

        Returns:
            pillar_coords: Unique coordinates of the pillars (M, 2)
            pillar_indices: The indices of the points in the pillars (N)
            pillar_counts: The number of points in each pillar (M,)
        """
        pillar_coords, pillar_indices, pillar_counts = torch.unique(
            coords, dim=0, 
            return_inverse=True, 
            return_counts=True
            )
        return pillar_coords, pillar_indices, pillar_counts

    def _pad_points_to_pillar(
        self,
        points: torch.Tensor,
        pillar_coords: torch.Tensor,
        pillar_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Stack points into a fixed-size pillar tensor.

        Args:
            points: Filtered point features (N, C).
            pillar_coords: Unique pillar cell indices (M, 2).
            pillar_indices: Pillar id per point, 0..M-1 (N,).

        Returns:
            Pillar tensor (M, max_points_per_pillar, C). Extra points per cell are
            dropped; shorter pillars stay zero-padded.
        """

        # TODO: Implement this in a more efficient way - vectorized implementation
        # TODO: Randomly sample points from each pillar if the number of points is greater than the max points per pillar
        num_pillars = pillar_coords.shape[0]
        k = self.max_points_per_pillar
        num_features = points.shape[1] if points.ndim == 2 else 0
        device, dtype = points.device, points.dtype

        pillar_points = torch.zeros(
            num_pillars, k, num_features, dtype=dtype, device=device
        )
        if points.numel() == 0:
            return pillar_points

        for pillar_idx in range(num_pillars):
            cell_points = points[pillar_indices == pillar_idx]
            n = cell_points.shape[0]
            if n > k:
                cell_points = cell_points[:k]
            elif n < k:
                pad = torch.zeros(k - n, num_features, dtype=dtype, device=device)
                cell_points = torch.cat([cell_points, pad], dim=0)
            pillar_points[pillar_idx] = cell_points
        return pillar_points

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the Pillarization layer.

        Args:
            points: The points to pillarize (N, C)

        Returns:
            dict with:
            pillars: (M, max_points_per_pillar, C)
            coordinates: (M, 2) pillar indices (ix, iy)
            num_points: (M,) non-padded points per pillar, at most ``max_points_per_pillar``
        """
        points = self._filter_points(points)
        coords = self._compute_pillar_coordinates(points)
        pillar_coords, pillar_indices, pillar_counts = self._group_points_by_pillar(coords)
        pillar_points = self._pad_points_to_pillar(points, pillar_coords, pillar_indices)
        retained = torch.minimum(
            pillar_counts,
            torch.tensor(self.max_points_per_pillar, device=pillar_counts.device),
        )

        return {
            "pillars": pillar_points,
            "coordinates": pillar_coords,
            "num_points": retained,
        }