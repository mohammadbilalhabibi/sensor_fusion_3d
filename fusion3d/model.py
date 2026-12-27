"""The detector: points -> grid cells -> bird's-eye-view network -> one prediction per output cell.

LiDAR-only and fusion are the same network. The only difference is what stands in the camera
columns of the points: zeros, or the scores of the image network for the pixel a point falls on.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .config import CLASSES, GRID, STRIDE

LIDAR_COLUMNS = 7  # offset to the cell centre (2), height, reflectivity, position (2), distance
CAMERA_COLUMNS = 5  # scores of the image network, see camera.py
BOX_COLUMNS = 11  # box values per output cell, see targets.py


@dataclass(frozen=True)
class Size:
    """Number of channels at the four resolutions 0.2, 0.4, 0.8 and 1.6 m."""

    cell: int = 32
    fine: int = 64
    middle: int = 96
    coarse: int = 160


def conv(inputs: int, outputs: int, kernel: int = 3, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, bias=False),
        nn.BatchNorm2d(outputs, eps=1e-3, momentum=0.02),
        nn.ReLU(inplace=True),
    )


class Residual(nn.Module):
    """Two convolutions whose result is added to the input."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.first = conv(channels, channels)
        self.second = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False), nn.BatchNorm2d(channels, eps=1e-3, momentum=0.02)
        )

    def forward(self, x: Tensor) -> Tensor:
        return torch.relu(x + self.second(self.first(x)))


class PointEncoder(nn.Module):
    """Describes every grid cell by the points inside it; there is no limit on their number.

    A small network looks at each point alone. The strongest answers of a cell are given back to
    its points, so that a second step can compare a point with its neighbours. Then the maximum and
    the mean over the points of a cell become the features of the cell.
    """

    def __init__(self, inputs: int, channels: int) -> None:
        super().__init__()
        self.first = nn.Sequential(
            nn.Linear(inputs, 32, bias=False), nn.BatchNorm1d(32, eps=1e-3, momentum=0.02), nn.ReLU()
        )
        self.second = nn.Sequential(
            nn.Linear(64, 32, bias=False), nn.BatchNorm1d(32, eps=1e-3, momentum=0.02), nn.ReLU()
        )
        self.mix = nn.Sequential(
            nn.Linear(65, channels, bias=False), nn.BatchNorm1d(channels, eps=1e-3, momentum=0.02), nn.ReLU()
        )

    def forward(self, points: Tensor, group: Tensor, cells: int) -> Tensor:
        """points (n, inputs); group (n,) number of the occupied cell of each point -> (cells, channels)."""
        x = self.first(points)
        x = self.second(torch.cat([x, pool_max(x, group, cells)[group]], dim=1))
        number = pool_sum(torch.ones_like(x[:, :1]), group, cells)
        mean = pool_sum(x, group, cells) / number
        return self.mix(torch.cat([pool_max(x, group, cells), mean, torch.log(number) / 3], dim=1))


def pool_max(x: Tensor, group: Tensor, cells: int) -> Tensor:
    """Maximum over the rows of x that belong to the same cell."""
    lowest = torch.full((cells, x.shape[1]), -torch.inf, dtype=x.dtype, device=x.device)
    return lowest.scatter_reduce(0, group[:, None].expand(-1, x.shape[1]), x, "amax")


def pool_sum(x: Tensor, group: Tensor, cells: int) -> Tensor:
    """Sum over the rows of x that belong to the same cell."""
    nothing = torch.zeros(cells, x.shape[1], dtype=x.dtype, device=x.device)
    return nothing.scatter_add(0, group[:, None].expand(-1, x.shape[1]), x)


class Detector(nn.Module):
    """Points of a batch of frames in, heat maps and boxes for every output cell out."""

    def __init__(self, size: Size = Size()) -> None:
        super().__init__()
        self.size = size
        self.points = PointEncoder(LIDAR_COLUMNS + CAMERA_COLUMNS, size.cell)
        self.to_fine = nn.Sequential(conv(size.cell, size.fine, 3, STRIDE), Residual(size.fine))
        self.to_middle = nn.Sequential(conv(size.fine, size.middle, 3, 2), Residual(size.middle), Residual(size.middle))
        self.to_coarse = nn.Sequential(
            conv(size.middle, size.coarse, 3, 2), Residual(size.coarse), Residual(size.coarse)
        )
        self.coarse_up = conv(size.coarse, size.middle, 1)
        self.merge_middle = conv(size.middle, size.middle)
        self.middle_up = conv(size.middle, size.fine, 1)
        self.merge_fine = conv(size.fine, size.fine)
        self.shared = conv(size.fine, size.fine)
        self.heat = nn.Conv2d(size.fine, len(CLASSES), 1)
        self.box = nn.Conv2d(size.fine, BOX_COLUMNS, 1)
        nn.init.constant_(self.heat.bias, -4.6)  # start with "1 % object" everywhere
        with torch.no_grad():  # the camera columns start without any influence
            self.points.first[0].weight[:, LIDAR_COLUMNS:] = 0

    def forward(
        self, points: Tensor, group: Tensor, place: Tensor, frames: int, shape: tuple[int, int] = GRID
    ) -> tuple[Tensor, Tensor]:
        return self.see(self.grid(points, group, place, frames, shape))

    def grid(self, points: Tensor, group: Tensor, place: Tensor, frames: int, shape: tuple[int, int] = GRID) -> Tensor:
        """Features of all grid cells, (frames, channels, *shape); empty cells are zero.

        points (n, columns) of all frames; group (n,) number of the occupied cell of each point;
        place (cells,) position of every occupied cell in the grids of all frames, counted through."""
        features = self.points(points, group, place.shape[0])
        rows, columns = shape
        grid = torch.zeros(frames * rows * columns, features.shape[1], dtype=features.dtype, device=features.device)
        grid = grid.index_copy(0, place, features)
        return grid.view(frames, rows, columns, -1).permute(0, 3, 1, 2)

    def see(self, grid: Tensor) -> tuple[Tensor, Tensor]:
        """The part that works on the grid: (heat values before the sigmoid, box values)."""
        fine = self.to_fine(grid)
        middle = self.to_middle(fine)
        coarse = self.to_coarse(middle)
        middle = self.merge_middle(middle + double(self.coarse_up(coarse)))
        fine = self.merge_fine(fine + double(self.middle_up(middle)))
        x = self.shared(fine)
        return self.heat(x), self.box(x)


def double(x: Tensor) -> Tensor:
    return nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")


def number_of_weights(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
