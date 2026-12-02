import torch
import torch.nn as nn
from src.models.encoders.lidar.bev_grid import BEVGridConfig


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

    