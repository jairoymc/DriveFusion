"""
BEVScatter is a module that scatters pillar features into a BEV grid.
"""

import torch
import torch.nn as nn

from geometry.bev_grid import BEVGridConfig


class BEVScatter(nn.Module):

    def __init__(self, grid: BEVGridConfig):
        super().__init__()
        self.grid = grid

    def forward(
        self,
        pillar_coords: torch.Tensor,
        pillar_features: torch.Tensor,
    ) -> torch.Tensor:

        # Get the number of pillars and feature channels
        m, c = pillar_features.shape

        # Get BEV spatial dimensions
        h, w = self.grid.shape

        # Initialize dense BEV feature map
        bev = pillar_features.new_zeros((c, h, w))

        # Scatter pillar features into the BEV grid
        ix = pillar_coords[:, 0] # (m,)
        iy = pillar_coords[:, 1] # (m,)

        bev[:, iy, ix] = pillar_features.T 

        return bev