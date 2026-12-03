"""
Pillar feature network

Input:
- Pillar coordinates (x, y)
- Pillar points (x, y, z, i)

Output:
- Pillar features (M, 32) - M is the number of pillars

The pillar feature network is a simple point cloud encoder that takes in the pillar coordinates and points, and outputs a 32-dimensional feature vector for each pillar.

The pillar coordinates are the (x, y) coordinates of the pillar in the BEV grid.

The pillar points are the points in the pillar.

The number of points in each pillar is the number of points in the pillar.



"""


import torch
import torch.nn as nn

from geometry.bev_grid import BEVGridConfig


class PillarFeatureNet(nn.Module):
    def __init__(self, grid: BEVGridConfig, in_channels: int = 4, out_channels: int = 32):
        super().__init__()
        self.grid = grid
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Add 5 channels for the decorated points
        # Channels: XYZI (4), cluster offset (3), pillar center offset (2)
        self.decorated_channels = in_channels + 5
        
        self.linear = nn.Linear(
            self.decorated_channels,
            out_channels,
            bias=False,
        )

        self.norm = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()

    def _pillar_centers_xy(self, pillar_coords: torch.Tensor) -> torch.Tensor:
        """Pillar cell centers in vehicle frame, shape (M, 2). ``pillar_coords`` are (ix, iy)."""
        x_min = self.grid.x_range[0]
        y_min = self.grid.y_range[0]
        dx, dy = self.grid.resolution

        ix = pillar_coords[:, 0].to(dtype=torch.float32)
        iy = pillar_coords[:, 1].to(dtype=torch.float32)
        x_center = x_min + (ix + 0.5) * dx
        y_center = y_min + (iy + 0.5) * dy
        return torch.stack([x_center, y_center], dim=1)

    def _add_positional_encodings(
        self,
        pillar_coords: torch.Tensor,
        pillar_points: torch.Tensor,
        num_points: torch.Tensor,
    ) -> torch.Tensor:

        # TODO: Implement this in a more efficient way - vectorized implementation

        m, k, _ = pillar_points.shape
        features = pillar_points.new_zeros((m, k, 9))
        centers_xy = self._pillar_centers_xy(pillar_coords)

        for i in range(m):

            # Number of valid points in this pillar
            n = int(num_points[i].item())

            if n == 0:
                continue

            # Extract valid points
            points = pillar_points[i, :n, :4]

            # Compute cluster centroid
            mean_xyz = points[:, :3].mean(dim=0)

            # Get geometric pillar center
            center_xy = centers_xy[i]

            for j in range(n):

                point = points[j]

                # Original XYZI
                features[i, j, :4] = point

                # Cluster offsets
                features[i, j, 4:7] = point[:3] - mean_xyz

                # Pillar center offsets
                features[i, j, 7:9] = point[:2] - center_xy

        return features

    def forward(
        self,
        pillar_coords: torch.Tensor,
        pillar_points: torch.Tensor,
        num_points: torch.Tensor,
    ) -> torch.Tensor:

        # Add positional encodings to the pillars
        features = self._add_positional_encodings(
            pillar_coords,
            pillar_points,
            num_points,
        )

        # Get the number of pillars and points per pillar
        m, k, _ = features.shape

        # Identify valid points
        slots = torch.arange(k, device=features.device)
        valid = slots[None, :] < num_points[:, None]

        # Handle an empty point cloud
        if m == 0:
            return features.new_zeros((0, self.out_channels))

        # Extract valid point features: (N_valid, 9)
        valid_features = features[valid]

        # Learn point features: (N_valid, 32)
        valid_features = self.linear(valid_features)
        valid_features = self.norm(valid_features)
        valid_features = self.relu(valid_features)

        # Restore pillar structure: (M, K, 32)
        point_features = features.new_zeros(
            (m, k, self.out_channels)
        )

        point_features[valid] = valid_features

        # Max pooling across points: (M, 32)
        # Max pooling is used to aggregate the point features into a single feature vector for each pillar.
        pillar_features = point_features.max(dim=1).values

        return pillar_features