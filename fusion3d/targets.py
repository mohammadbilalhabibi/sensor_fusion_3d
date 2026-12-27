"""What the network should answer for a set of boxes, and the way back from answers to boxes.

The output grid has cells of 0.4 m. For every class there is a heat map: 1 in the cell of an object
centre, falling off around it like a bell curve, 0 elsewhere (idea of CenterNet and CenterPoint).
The box values are learned in the 3 x 3 cells around each centre:

    0-1   way from the middle of the cell to the centre of the object, in cells
    2     height of the centre in metres
    3-5   logarithm of length, width, height
    6-7   sine and cosine of twice the yaw angle: the axis of the box. A car seen from the front
          and from the back has the same box, so this value never jumps between two answers.
    8-9   sine and cosine of the yaw angle: only used to decide which end is the front
    10    how well the network's own box fits (3D overlap with the label), before the sigmoid
"""

from dataclasses import dataclass

import numpy as np

from .config import CELL, CLASSES, GRID, STRIDE, X_RANGE, Y_RANGE
from .geometry import suppress

SIDE = CELL * STRIDE  # metres
SHAPE = (GRID[0] // STRIDE, GRID[1] // STRIDE)  # rows run along x, columns along y
IGNORE_FOR = {"Van": "Car", "Person_sitting": "Pedestrian"}  # looks similar, is not an error


@dataclass
class Targets:
    """Wanted answers for one frame. The box values are given for p cells near object centres."""

    heat: np.ndarray  # (classes, rows, columns)
    mask: np.ndarray  # (classes, rows, columns) False where the heat map is not judged
    cell: np.ndarray  # (p,) row * columns + column
    values: np.ndarray  # (p, 10) box values 0-9
    weight: np.ndarray  # (p,) 1 in the cell of the centre, less in the cells around it
    boxes: np.ndarray  # (p, 7) the labelled box itself, to measure the overlap
    objects: int  # number of objects with a heat map peak
    corner: tuple[int, int] = (0, 0)  # first row and column of the maps if they are only a part of the grid


def spread(length: float, width: float) -> float:
    """Width (sigma, in cells) of the bell curve around a centre; larger for larger objects."""
    return max(5.0, 2 * np.floor(0.35 * np.sqrt(length * width) / SIDE) + 1) / 6


def encode(boxes: np.ndarray, names: np.ndarray, seen: np.ndarray) -> Targets:
    """boxes (n, 7) in the LiDAR frame; seen (n,) False for objects without enough LiDAR points."""
    heat, mask = np.zeros((len(CLASSES), *SHAPE), dtype=np.float32), np.ones((len(CLASSES), *SHAPE), dtype=bool)
    best, owner = np.zeros(SHAPE, dtype=np.float32), np.full(SHAPE, -1)
    row = (boxes[:, 0] - X_RANGE[0]) / SIDE - 0.5  # position in cells, 0 = middle of the first cell
    column = (boxes[:, 1] - Y_RANGE[0]) / SIDE - 0.5
    objects = 0
    for i, name in enumerate(names):
        wanted = IGNORE_FOR.get(name, name)
        if wanted not in CLASSES:
            continue
        c, r0, c0 = CLASSES.index(wanted), int(np.floor(row[i] + 0.5)), int(np.floor(column[i] + 0.5))
        if not (0 <= r0 < SHAPE[0] and 0 <= c0 < SHAPE[1]):
            continue
        if name != wanted or not seen[i]:  # neither right nor wrong to find these
            reach = int(np.ceil(np.hypot(boxes[i, 3], boxes[i, 4]) / 2 / SIDE))
            mask[c, max(r0 - reach, 0) : r0 + reach + 1, max(c0 - reach, 0) : c0 + reach + 1] = False
            continue
        sigma = spread(boxes[i, 3], boxes[i, 4])
        reach = int(np.ceil(3 * sigma))
        rows = np.arange(max(r0 - reach, 0), min(r0 + reach + 1, SHAPE[0]))
        columns = np.arange(max(c0 - reach, 0), min(c0 + reach + 1, SHAPE[1]))
        bell = np.exp(-((rows[:, None] - r0) ** 2 + (columns[None] - c0) ** 2) / (2 * sigma**2))
        area = np.ix_(rows, columns)
        heat[c][area] = np.maximum(heat[c][area], bell)
        near = np.ix_(rows[np.abs(rows - r0) <= 1], columns[np.abs(columns - c0) <= 1])
        part = bell[np.abs(rows - r0) <= 1][:, np.abs(columns - c0) <= 1]
        closer = part > best[near]
        best[near] = np.where(closer, part, best[near])
        owner[near] = np.where(closer, i, owner[near])
        objects += 1
    mask |= heat == 1  # the centre of a real object always counts
    r, c = np.nonzero(owner >= 0)
    b = boxes[owner[r, c]]
    yaw = b[:, 6]
    values = np.column_stack(
        [
            row[owner[r, c]] - r,
            column[owner[r, c]] - c,
            b[:, 2],
            np.log(b[:, 3:6]),
            np.sin(2 * yaw),
            np.cos(2 * yaw),
            np.sin(yaw),
            np.cos(yaw),
        ]
    )
    return Targets(heat, mask, r * SHAPE[1] + c, values.astype(np.float32), best[r, c], b, objects)


def decode_boxes(values: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Boxes (n, 7) from the box values (n, 10 or more) predicted in the given output cells."""
    values = np.asarray(values, dtype=float)
    x = (cell // SHAPE[1] + 0.5 + values[:, 0]) * SIDE + X_RANGE[0]
    y = (cell % SHAPE[1] + 0.5 + values[:, 1]) * SIDE + Y_RANGE[0]
    yaw = np.arctan2(values[:, 6], values[:, 7]) / 2
    backwards = np.sin(yaw) * values[:, 8] + np.cos(yaw) * values[:, 9] < 0
    yaw = np.where(backwards, np.where(yaw > 0, yaw - np.pi, yaw + np.pi), yaw)
    size = np.exp(np.clip(values[:, 3:6], -3, 3))
    return np.column_stack([x, y, values[:, 2], size, yaw])


@dataclass(frozen=True)
class Decoding:
    """Settings for the step from network answers to a list of objects; chosen on development data by
    scripts/choose_settings.py."""

    lowest: float = 0.15  # smallest heat value that is looked at
    most: int = 60  # objects per frame
    fit_power: float = 0.5  # how much the network's own guess of the fit counts in the score
    overlap: float = 0.1  # boxes of one class that overlap more than this are the same object


AROUND = np.mgrid[0:3, 0:3].reshape(2, 9)  # a cell and its eight neighbours, in a map with a border of one cell


def decode(
    heat: np.ndarray, values: np.ndarray, how: Decoding = Decoding()
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boxes (n, 7), class numbers (n,) and scores (n,) of one frame, best first.

    heat (classes, rows, columns) and values (11, rows, columns) are the raw network answers.
    """
    kind, row, column = np.nonzero(heat > np.log(how.lowest / (1 - how.lowest)))
    padded = np.pad(heat, ((0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
    around = padded[kind[:, None], row[:, None] + AROUND[0], column[:, None] + AROUND[1]].max(axis=1)
    highest = heat[kind, row, column] == around  # local maxima
    kind, row, column = kind[highest], row[highest], column[highest]
    peak = 1 / (1 + np.exp(-heat[kind, row, column].astype(float)))
    order = np.argsort(-peak, kind="stable")[: 4 * how.most]
    kind, row, column, peak = kind[order], row[order], column[order], peak[order]
    found = values[:, row, column].T
    boxes = decode_boxes(found, row * SHAPE[1] + column)
    fit = 1 / (1 + np.exp(-found[:, 10].astype(float)))
    scores = peak ** (1 - how.fit_power) * fit**how.fit_power
    keep = np.concatenate(
        [
            np.flatnonzero(kind == k)[suppress(boxes[kind == k], scores[kind == k], how.overlap)]
            for k in range(len(CLASSES))
        ]
    ).astype(int)
    keep = keep[np.argsort(-scores[keep], kind="stable")][: how.most]
    return boxes[keep], kind[keep], scores[keep]
