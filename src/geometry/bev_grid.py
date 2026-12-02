""" BEV Grid configuration and utilities. """

import torch
from dataclasses import dataclass

@dataclass(frozen=True) # Make the class immutable
class BEVGridConfig:
    x_range: tuple[float, float] = (-50.0, 50.0)
    y_range: tuple[float, float] = (-50.0, 50.0)
    z_range: tuple[float, float] = (-3.0, 3.0)

    resolution: tuple[float, float] = (0.5, 0.5)

    def __post_init__(self):
        for bound in (self.x_range, self.y_range, self.z_range):
            if bound[0] >= bound[1]:
                raise ValueError(f"Invalid range: {bound}")

        if self.resolution[0] <= 0 or self.resolution[1] <= 0:
            raise ValueError(f"Invalid resolution: {self.resolution}")

        for bound, resolution in zip((self.x_range, self.y_range, self.z_range), self.resolution):
            size = (bound[1] - bound[0]) / resolution
            if size != int(size):
                raise ValueError(f"Invalid resolution: {resolution} for range {bound}")

    @property # Make the property read-only
    def width(self) -> int:
        return int((self.x_range[1] - self.x_range[0]) / self.resolution[0])

    @property
    def height(self) -> int:
        return int((self.y_range[1] - self.y_range[0]) / self.resolution[1])

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width