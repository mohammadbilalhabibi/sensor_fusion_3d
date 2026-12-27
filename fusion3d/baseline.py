"""A detector without any learning, to show what the task is worth: remove the road, group the
remaining points, fit a box around each group and name it by its size."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .config import CLASSES, X_RANGE, Y_RANGE
from .dataset import load_scene
from .detections import Detections


@dataclass(frozen=True)
class Rules:
    """Chosen on development data by scripts/choose_settings.py."""

    cell: float = 0.3  # metres; occupied cells that touch belong to the same object
    above: float = 0.2  # metres above the road where an object begins
    fewest: int = 15  # points


# Typical length, width, height of the labelled objects in the fitting frames (metres).
TYPICAL = {"Car": (3.9, 1.6, 1.5), "Pedestrian": (0.8, 0.6, 1.75), "Cyclist": (1.75, 0.6, 1.75)}


def road_height(points: np.ndarray, side: float = 2.0) -> np.ndarray:
    """Height of the road under every point: the lowest points of squares of 2 m, smoothed, because
    a square full of car shows no road."""
    shape = (round((X_RANGE[1] - X_RANGE[0]) / side) + 1, round((Y_RANGE[1] - Y_RANGE[0]) / side) + 1)
    r, c = ((points[:, 0] - X_RANGE[0]) / side).astype(int), ((points[:, 1] - Y_RANGE[0]) / side).astype(int)
    lowest = np.full(shape, np.inf)
    np.minimum.at(lowest, (r, c), points[:, 2])
    known = np.isfinite(lowest)
    lowest[known & (np.abs(lowest + 1.7) > 1.0)] = -1.7  # reflections below the road, walls without a foot
    lowest = np.where(known, lowest, -1.7)
    smooth = ndimage.percentile_filter(lowest, 30, size=3)
    return np.minimum(lowest, smooth + 0.2)[r, c]


def fit_box(points: np.ndarray, floor: float) -> np.ndarray:
    """Smallest upright box around a group of points; the direction is found by trying 45 angles."""
    angles = np.linspace(0, np.pi / 2, 45, endpoint=False)
    turn = np.stack([np.cos(angles), np.sin(angles)])  # (2, k)
    along, across = points[:, :2] @ turn, points[:, :2] @ np.stack([-turn[1], turn[0]])
    low, high = np.stack([along.min(0), across.min(0)]), np.stack([along.max(0), across.max(0)])
    # points near an edge of the box are good: an L shape has two such edges
    gap = np.minimum(np.minimum(along - low[0], high[0] - along), np.minimum(across - low[1], high[1] - across))
    k = int(np.argmax((1 / np.maximum(gap, 0.05)).mean(axis=0)))
    middle = (low[:, k] + high[:, k]) / 2
    centre = middle[0] * turn[:, k] + middle[1] * np.array([-turn[1, k], turn[0, k]])
    length, width = high[:, k] - low[:, k]
    top, yaw = points[:, 2].max(), angles[k]
    if width > length:
        length, width, yaw = width, length, yaw + np.pi / 2
    return np.array([*centre, (floor + top) / 2, length, width, top - floor, yaw])


def grown(box: np.ndarray, name: str) -> np.ndarray:
    """The LiDAR sees only the near sides. The box gets the typical size of its class and grows away
    from the sensor, so that the seen sides stay where they are."""
    out = box.copy()
    axis = np.array([np.cos(box[6]), np.sin(box[6])])
    for i, direction in ((3, axis), (4, np.array([-axis[1], axis[0]]))):
        size = max(TYPICAL[name][i - 3], min(box[i], 1.2 * TYPICAL[name][i - 3]))
        away = np.sign(box[:2] @ direction) or 1.0
        out[:2] += direction * away * (size - box[i]) / 2
        out[i] = size
    bottom = box[2] - box[5] / 2
    out[5] = np.clip(box[5], 0.85 * TYPICAL[name][2], 1.2 * TYPICAL[name][2])
    out[2] = bottom + out[5] / 2
    return out


def name_of(box: np.ndarray) -> tuple[str, float] | None:
    """Class and a score between 0 and 1 from length, width and height; None if nothing fits."""
    length, width, height = box[3:6]
    fits = {}
    if 1.1 < height < 2.1 and 1.2 < length < 5.2 and width < 2.2 and length * max(width, 0.5) > 1.0:
        fits["Car"] = -abs(height - 1.5) / 0.3 - max(0.0, 1.5 - width) / 1.5 - max(0.0, 3.5 - length) / 3
    if 1.2 < height < 2.1 and length < 1.2 and width < 0.9:
        fits["Pedestrian"] = -abs(height - 1.7) / 0.2 - abs(length - 0.7) / 0.4
    if 1.3 < height < 2.1 and 1.2 <= length < 2.2 and width < 1.0:
        fits["Cyclist"] = -abs(height - 1.7) / 0.2 - abs(length - 1.7) / 0.4
    if not fits:
        return None
    best = max(fits, key=fits.get)
    return best, float(np.exp(fits[best] / 2))


def find(points: np.ndarray, rules: Rules = Rules()) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boxes (n, 7), class numbers and scores for the points (m, 3+) of one frame."""
    floor = road_height(points)
    high = (points[:, 2] > floor + rules.above) & (points[:, 2] < floor + 2.5)
    points, floor = points[high], floor[high]
    shape = (round((X_RANGE[1] - X_RANGE[0]) / rules.cell), round((Y_RANGE[1] - Y_RANGE[0]) / rules.cell))
    r = np.minimum(((points[:, 0] - X_RANGE[0]) / rules.cell).astype(int), shape[0] - 1)
    c = np.minimum(((points[:, 1] - Y_RANGE[0]) / rules.cell).astype(int), shape[1] - 1)
    filled = np.zeros(shape, dtype=bool)
    filled[r, c] = True
    group = ndimage.label(filled, structure=np.ones((3, 3)))[0][r, c]
    order = np.argsort(group, kind="stable")
    boxes, kinds, scores = [], [], []
    for part in np.split(order, np.flatnonzero(np.diff(group[order])) + 1):
        if len(part) < rules.fewest:
            continue
        box = fit_box(points[part], float(np.median(floor[part])))
        named = name_of(box)
        if named:
            boxes.append(grown(box, named[0]))
            kinds.append(CLASSES.index(named[0]))
            scores.append(named[1] * len(part) / (len(part) + 30))
    return np.array(boxes).reshape(-1, 7), np.array(kinds, dtype=int), np.array(scores, dtype=float)


def run(frames: list[int], rules: Rules = Rules(), lasers: int = 64) -> Detections:
    found = Detections()
    for frame in frames:
        found.add(frame, *find(load_scene(frame, lasers=lasers).points, rules))
    return found
