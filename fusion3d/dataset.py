"""Training and test examples: load a frame, paint its points with camera scores, vary it, sort it into cells."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor

from . import kitti
from .config import CELL, CLASSES, COMPACT, GRID, STRIDE, X_RANGE, Y_RANGE, Z_RANGE
from .convert import read_points
from .geometry import iou_matrix, points_in_box, wrap
from .model import CAMERA_COLUMNS, LIDAR_COLUMNS
from .targets import SHAPE, Targets, encode

# A painter gives every point (n, 5) of a frame its camera columns (n, CAMERA_COLUMNS).
Painter = Callable[[int, np.ndarray], np.ndarray]


@dataclass
class Scene:
    """Points and labelled boxes of one frame in the LiDAR frame."""

    points: np.ndarray  # (n, 5) x, y, z, reflectivity, laser number
    paint: np.ndarray  # (n, CAMERA_COLUMNS)
    boxes: np.ndarray  # (m, 7)
    names: np.ndarray  # (m,)


def no_camera(frame: int, points: np.ndarray) -> np.ndarray:
    """The painter of the LiDAR-only network."""
    return np.zeros((len(points), CAMERA_COLUMNS), dtype=np.float32)


def available(frames: list[int]) -> list[int]:
    """The frames that are already downloaded and converted."""
    here = {p.stem for p in (COMPACT / "points").glob("??????.npy")}
    return [f for f in frames if f"{f:06d}" in here]


def in_grid(points: np.ndarray) -> np.ndarray:
    return (
        (points[:, 0] >= X_RANGE[0])
        & (points[:, 0] < X_RANGE[1])
        & (points[:, 1] >= Y_RANGE[0])
        & (points[:, 1] < Y_RANGE[1])
        & (points[:, 2] >= Z_RANGE[0])
        & (points[:, 2] < Z_RANGE[1])
    )


def load_scene(frame: int, painter: Painter = no_camera, lasers: int = 64) -> Scene:
    """One frame as it is; lasers: 64, 32, 16 or 8, evenly chosen from the 64 of the sensor."""
    points, objects = read_points(frame), kitti.labels(frame)
    points = points[in_grid(points)]
    if lasers != 64:
        points = points[points[:, 4].astype(int) % (64 // lasers) == 0]
    objects = objects[objects.name != "DontCare"]
    return Scene(points, painter(frame, points), kitti.boxes_to_lidar(objects, kitti.calibration(frame)), objects.name)


@dataclass
class Example:
    """What the network gets for one frame, and what it should answer."""

    inputs: np.ndarray  # (n, LIDAR_COLUMNS + CAMERA_COLUMNS)
    cell: np.ndarray  # (n,) row * columns + column of the grid cell of each point
    targets: Targets | None = None
    shape: tuple[int, int] = GRID  # rows and columns


def network_inputs(points: np.ndarray, paint: np.ndarray) -> Example:
    row, column = (points[:, 0] - X_RANGE[0]) / CELL, (points[:, 1] - Y_RANGE[0]) / CELL
    r, c = np.minimum(row.astype(int), GRID[0] - 1), np.minimum(column.astype(int), GRID[1] - 1)
    inputs = np.empty((len(points), LIDAR_COLUMNS + CAMERA_COLUMNS), dtype=np.float32)
    inputs[:, 0], inputs[:, 1] = 2 * (row - r) - 1, 2 * (column - c) - 1
    inputs[:, 2], inputs[:, 3] = points[:, 2] + 1, points[:, 3]
    inputs[:, 4], inputs[:, 5] = points[:, 0] / 25 - 1, points[:, 1] / 25
    inputs[:, 6] = np.hypot(points[:, 0], points[:, 1]) / 25 - 1
    inputs[:, LIDAR_COLUMNS:] = paint
    return Example(inputs, r * GRID[1] + c)


def example(scene: Scene) -> Example:
    seen = np.array([points_in_box(scene.points, b).sum() >= 3 for b in scene.boxes], dtype=bool)
    return replace(network_inputs(scene.points, scene.paint), targets=encode(scene.boxes, scene.names, seen))


def cut_window(example: Example, side: int, rng: np.random.Generator) -> Example:
    """Keeps a square of side x side grid cells, more often one with many objects.

    Large parts of the grid are empty, but cost as much time as the rest. The network consists of
    convolutions only, so it can learn from a part of the grid and later look at all of it.
    """
    t, step = example.targets, 8  # cells; the coarsest layer of the network has cells of this size
    centres = np.argwhere(t.heat.max(axis=0) == 1) * STRIDE
    corners = np.stack(np.meshgrid(*(np.arange(0, n - side + 1, step) for n in GRID), indexing="ij"), -1).reshape(-1, 2)
    inside = np.all((centres[None] >= corners[:, None]) & (centres[None] < corners[:, None] + side), axis=2).sum(axis=1)
    chance = (1.0 + inside) ** 2
    first = corners[rng.choice(len(corners), p=chance / chance.sum())]
    row, column = example.cell // GRID[1] - first[0], example.cell % GRID[1] - first[1]
    keep = (row >= 0) & (row < side) & (column >= 0) & (column < side)
    (a, b), n = first // STRIDE, side // STRIDE
    heat, mask = t.heat[:, a : a + n, b : b + n], t.mask[:, a : a + n, b : b + n]
    r, c = t.cell // SHAPE[1] - a, t.cell % SHAPE[1] - b
    near = (r >= 0) & (r < n) & (c >= 0) & (c < n)
    targets = Targets(
        heat,
        mask,
        t.cell[near],
        t.values[near],
        t.weight[near],
        t.boxes[near],
        int((heat == 1).sum()),
        (int(a), int(b)),
    )
    return Example(example.inputs[keep], row[keep] * side + column[keep], targets, (side, side))


def batch(examples: list[Example]) -> tuple[Tensor, Tensor, Tensor, int, tuple[int, int]]:
    """Joins frames; returns the arguments of Detector.forward."""
    group, place, start = [], [], 0
    for i, e in enumerate(examples):
        cells, number = np.unique(e.cell, return_inverse=True)
        group.append(number + start)
        place.append(cells + i * e.shape[0] * e.shape[1])
        start += len(cells)
    return (
        torch.from_numpy(np.concatenate([e.inputs for e in examples])),
        torch.from_numpy(np.concatenate(group)).long(),  # NumPy 1 on Windows counts with 32 bits
        torch.from_numpy(np.concatenate(place)).long(),
        len(examples),
        examples[0].shape,
    )


class ObjectLibrary:
    """All labelled cars, pedestrians and cyclists of the fitting frames, to be pasted into other frames
    (idea of SECOND). KITTI frames hold few pedestrians and cyclists; this shows the network more."""

    def __init__(self, frames: list[int]) -> None:
        self.frame: dict[str, list[int]] = {n: [] for n in CLASSES}
        self.points: dict[str, list[np.ndarray]] = {n: [] for n in CLASSES}
        self.box: dict[str, list[np.ndarray]] = {n: [] for n in CLASSES}
        for frame in frames:
            objects = kitti.labels(frame)
            objects = objects[np.isin(objects.name, CLASSES) & (objects.occlusion <= 2) & (objects.truncation <= 0.5)]
            if not len(objects):
                continue
            points = np.load(COMPACT / "points" / f"{frame:06d}.npy")
            metres = points[:, :3] * 0.002
            for name, box in zip(objects.name, kitti.boxes_to_lidar(objects, kitti.calibration(frame)), strict=True):
                inside = points_in_box(metres, box)
                if inside.sum() >= 5:
                    self.frame[name].append(frame)
                    self.points[name].append(points[inside])
                    self.box[name].append(box)

    def __len__(self) -> int:
        return sum(len(v) for v in self.box.values())

    def get(self, name: str, i: int) -> tuple[int, np.ndarray, np.ndarray]:
        """(frame, points (n, 5) as from read_points, box) of one object."""
        points = self.points[name][i].astype(np.float32)
        points[:, :3] *= 0.002
        points[:, 3] /= 255
        return self.frame[name][i], points, self.box[name][i].copy()


@dataclass(frozen=True)
class Variation:
    """How strongly training frames are changed."""

    objects: tuple[int, int, int] = (12, 8, 8)  # cars, pedestrians, cyclists after pasting
    turn: float = np.pi / 4  # radians to each side
    scale: float = 0.05
    shift: float = 0.2  # metres
    window: int = 160  # side of the part of the grid that is shown, in cells


class DepthMap:
    """Distance to the nearest point in every direction, in steps of half a degree. Used to find out
    what the LiDAR could not see because something stands in front of it."""

    def __init__(self, points: np.ndarray) -> None:
        self.nearest = np.full((720, 180), np.inf, dtype=np.float32)
        direction, distance = self.look(points)
        np.minimum.at(self.nearest, direction, distance)

    @staticmethod
    def look(points: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
        flat = np.hypot(points[:, 0], points[:, 1])
        around = (np.degrees(np.arctan2(points[:, 1], points[:, 0])) * 2).astype(int) % 720
        up = np.clip((np.degrees(np.arctan2(points[:, 2], flat)) * 2).astype(int) + 90, 0, 179)
        return (around, up), np.hypot(flat, points[:, 2])

    def hidden(self, points: np.ndarray) -> float:
        """Share of the points with something at least one metre in front of them."""
        direction, distance = self.look(points)
        return float(np.mean(self.nearest[direction] < distance - 1))


def paste_objects(
    scene: Scene, library: ObjectLibrary, painter: Painter, wanted: tuple[int, int, int], rng: np.random.Generator
) -> Scene:
    """Adds objects of other frames at the place where they were recorded.

    An object is left out if it would touch another box, stand in a wall or be hidden behind
    something, and it is moved up or down onto the road of this frame. Its points are painted in
    their own frame, so that LiDAR and camera still belong together.
    """
    points, boxes = [scene.points], scene.boxes
    paint, names = [scene.paint], list(scene.names)
    keep, depth = np.ones(len(scene.points), dtype=bool), DepthMap(scene.points)
    for name, limit in zip(CLASSES, wanted, strict=True):
        missing = limit - names.count(name)
        if missing <= 0 or not library.box[name]:
            continue
        for i in rng.choice(len(library.box[name]), size=min(missing, len(library.box[name])), replace=False):
            frame, extra, box = library.get(name, int(i))
            gap = np.hypot(boxes[:, 0] - box[0], boxes[:, 1] - box[1])
            close = boxes[gap < np.hypot(box[3], box[4]) + 6]
            if len(close) and iou_matrix(box[None] + [0, 0, 0, 0.4, 0.4, 0, 0], close)[0].max() > 0:
                continue
            around = np.flatnonzero(np.hypot(scene.points[:, 0] - box[0], scene.points[:, 1] - box[1]) < 4)
            raised = extra
            if len(around) >= 10:
                fifth = len(around) // 20
                lift = np.partition(scene.points[around, 2], fifth)[fifth] - (box[2] - box[5] / 2)
                if abs(lift) > 1:
                    continue
                box[2] += lift
                raised = extra.copy()
                raised[:, 2] += lift
            blocked = around[points_in_box(scene.points[around], box, margin=0.1)]
            in_wall = np.sum(scene.points[blocked, 2] > box[2] - box[5] / 2 + 0.3) > 5
            if in_wall or depth.hidden(raised) > 0.5:
                continue
            keep[blocked] = False
            points.append(raised)
            paint.append(painter(frame, extra))
            boxes = np.concatenate([boxes, box[None]])
            names.append(name)
    points[0], paint[0] = points[0][keep], paint[0][keep]
    return Scene(np.concatenate(points), np.concatenate(paint), boxes, np.array(names, dtype=object))


def move_scene(scene: Scene, how: Variation, rng: np.random.Generator) -> Scene:
    """Mirrors, turns, scales and shifts a whole frame; the camera columns simply travel along."""
    points, boxes = scene.points.copy(), scene.boxes.copy()
    if rng.random() < 0.5:
        points[:, 1], boxes[:, 1], boxes[:, 6] = -points[:, 1], -boxes[:, 1], -boxes[:, 6]
    angle, factor = rng.uniform(-how.turn, how.turn), rng.uniform(1 - how.scale, 1 + how.scale)
    c, s = np.cos(angle), np.sin(angle)
    turn = factor * np.array([[c, s], [-s, c]])
    shift = rng.normal(0, how.shift, 3) * [1, 1, 0.5]
    points[:, :2], points[:, 2] = points[:, :2] @ turn, points[:, 2] * factor
    boxes[:, :2], boxes[:, 2] = boxes[:, :2] @ turn, boxes[:, 2] * factor
    points[:, :3] += shift.astype(np.float32)
    boxes[:, :3] += shift
    boxes[:, 3:6] *= factor
    boxes[:, 6] = wrap(boxes[:, 6] + angle)
    keep = in_grid(points)
    return Scene(points[keep], scene.paint[keep], boxes, scene.names)


def training_example(
    frame: int, library: ObjectLibrary, painter: Painter, how: Variation, rng: np.random.Generator
) -> Example:
    scene = load_scene(frame, painter)
    scene = paste_objects(scene, library, painter, how.objects, rng)
    return cut_window(example(move_scene(scene, how, rng)), how.window, rng)
