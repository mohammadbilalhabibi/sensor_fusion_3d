"""Reads the KITTI files: calibration, labels, drives, and the split into three sets of drives.

KITTI labels use the camera frame (x right, y down, z forward) and give the middle of the bottom
side of a box. This project works in the LiDAR frame (x forward, y left, z up) with box centres.
"""

import functools
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import RAW
from .geometry import EDGES, box_corners, wrap


@dataclass(frozen=True)
class Calibration:
    """How a LiDAR point gets into the left colour image."""

    projection: np.ndarray  # (3, 4) P2: rectified camera frame -> pixels
    lidar_to_camera: np.ndarray  # (4, 4) R0_rect * Tr_velo_to_cam

    def to_camera(self, points: np.ndarray) -> np.ndarray:
        """Points (..., 3) of the LiDAR frame in the camera frame."""
        return points @ self.lidar_to_camera[:3, :3].T + self.lidar_to_camera[:3, 3]

    def to_lidar(self, points: np.ndarray) -> np.ndarray:
        """Points (..., 3) of the camera frame in the LiDAR frame."""
        return (points - self.lidar_to_camera[:3, 3]) @ self.lidar_to_camera[:3, :3]

    def camera_to_pixel(self, points: np.ndarray) -> np.ndarray:
        """Pixel position (..., 2) of points in the camera frame."""
        p = points @ self.projection[:, :3].T + self.projection[:, 3]
        return p[..., :2] / np.where(np.abs(p[..., 2:]) < 1e-6, 1e-6, p[..., 2:])

    def to_pixel(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel position (..., 2) and depth (...) of points in the LiDAR frame."""
        camera = self.to_camera(points)
        return self.camera_to_pixel(camera), camera[..., 2]


@dataclass
class Objects:
    """Labelled or detected objects of one frame, as in a KITTI label file (camera frame)."""

    name: np.ndarray  # (n,) Car, Pedestrian, Cyclist, Van, ..., DontCare
    truncation: np.ndarray  # (n,) 0 completely in the image ... 1 outside
    occlusion: np.ndarray  # (n,) 0 visible, 1 partly, 2 largely occluded, 3 unknown
    alpha: np.ndarray  # (n,) direction as seen from the camera
    box2d: np.ndarray  # (n, 4) left, top, right, bottom in pixels
    size: np.ndarray  # (n, 3) height, width, length
    location: np.ndarray  # (n, 3) middle of the bottom side
    rotation_y: np.ndarray  # (n,)
    score: np.ndarray  # (n,) only meaningful for detections

    def __len__(self) -> int:
        return len(self.name)

    def __getitem__(self, keep: np.ndarray) -> "Objects":
        return Objects(*(getattr(self, f)[keep] for f in self.__dataclass_fields__))

    @staticmethod
    def parse(text: str) -> "Objects":
        """Reads the lines of a KITTI label or result file."""
        rows = [line.split() for line in text.splitlines() if line.strip()]
        v = np.array([[float(x) for x in r[1:15]] for r in rows]).reshape(-1, 14)
        score = np.array([float(r[15]) if len(r) > 15 else 1.0 for r in rows])
        return Objects(
            np.array([r[0] for r in rows], dtype=object),
            v[:, 0],
            v[:, 1].astype(int),
            v[:, 2],
            v[:, 3:7],
            v[:, 7:10],
            v[:, 10:13],
            v[:, 13],
            score,
        )

    def format(self) -> str:
        """The objects as lines of a KITTI result file."""
        rows = zip(
            self.name,
            self.truncation,
            self.occlusion,
            self.alpha,
            self.box2d,
            self.size,
            self.location,
            self.rotation_y,
            self.score,
            strict=True,
        )
        return "".join(
            f"{n} {t:.2f} {o:d} {a:.4f} " + " ".join(f"{x:.4f}" for x in (*b, *s, *p, r)) + f" {c:.6f}\n"
            for n, t, o, a, b, s, p, r, c in rows
        )


def read_calibration(path: Path) -> Calibration:
    lines = dict(line.split(":", 1) for line in Path(path).read_text().splitlines() if ":" in line)
    rectify, move = np.eye(4), np.eye(4)
    rectify[:3, :3] = np.array(lines["R0_rect"].split(), dtype=float).reshape(3, 3)
    move[:3] = np.array(lines["Tr_velo_to_cam"].split(), dtype=float).reshape(3, 4)
    return Calibration(np.array(lines["P2"].split(), dtype=float).reshape(3, 4), rectify @ move)


def calibration(frame: int) -> Calibration:
    return read_calibration(RAW / "training" / "calib" / f"{frame:06d}.txt")


def labels(frame: int) -> Objects:
    return Objects.parse((RAW / "training" / "label_2" / f"{frame:06d}.txt").read_text())


def boxes_to_lidar(objects: Objects, calib: Calibration) -> np.ndarray:
    """Boxes (n, 7) in the LiDAR frame."""
    h, w, length = objects.size.T
    centre = calib.to_lidar(objects.location - np.stack([0 * h, h / 2, 0 * h], axis=1))
    heading = np.stack([np.cos(objects.rotation_y), 0 * h, -np.sin(objects.rotation_y)], axis=1)
    heading = heading @ calib.lidar_to_camera[:3, :3]
    return np.column_stack([centre, length, w, h, np.arctan2(heading[:, 1], heading[:, 0])])


def boxes_to_objects(
    boxes: np.ndarray, names: np.ndarray, scores: np.ndarray, calib: Calibration, image_size: tuple[int, int]
) -> Objects:
    """Boxes of the LiDAR frame as KITTI objects; boxes outside the image (width, height) are left out."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 7)
    box2d, visible = image_boxes(boxes, calib, image_size)
    boxes, names, scores, box2d = (
        boxes[visible],
        np.asarray(names, dtype=object)[visible],
        scores[visible],
        box2d[visible],
    )
    n = len(boxes)
    location = calib.to_camera(boxes[:, :3]) + np.stack([np.zeros(n), boxes[:, 5] / 2, np.zeros(n)], axis=1)
    heading = np.stack([np.cos(boxes[:, 6]), np.sin(boxes[:, 6]), np.zeros(n)], axis=1)
    heading = heading @ calib.lidar_to_camera[:3, :3].T
    rotation_y = np.arctan2(-heading[:, 2], heading[:, 0])
    alpha = wrap(rotation_y - np.arctan2(location[:, 0], location[:, 2]))
    return Objects(
        names,
        np.zeros(n),
        np.zeros(n, dtype=int),
        alpha,
        box2d,
        boxes[:, [5, 4, 3]],
        location,
        rotation_y,
        np.asarray(scores, dtype=float),
    )


def clipped_edges(boxes: np.ndarray, calib: Calibration, near: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """The 12 edges of each box in pixels, (n, 12, 2, 2), cut off at the near plane of the camera,
    and a mask (n, 12) of the edges that are at least partly in front of it."""
    corners = calib.to_camera(box_corners(boxes))
    a, b = corners[:, [e[0] for e in EDGES]], corners[:, [e[1] for e in EDGES]]
    za, zb = a[..., 2:], b[..., 2:]
    span = np.where(np.abs(zb - za) < 1e-9, 1e-9, zb - za)
    cut = a + (near - za) / span * (b - a)
    ends = np.stack([np.where(za < near, cut, a), np.where(zb < near, cut, b)], axis=2)
    return calib.camera_to_pixel(ends), (np.maximum(za, zb) > near)[..., 0]


def image_boxes(boxes: np.ndarray, calib: Calibration, image_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Rectangles (n, 4) around the boxes in the image, cut off at its border, and a mask of the visible ones."""
    if not len(boxes):
        return np.zeros((0, 4)), np.zeros(0, dtype=bool)
    ends, seen = clipped_edges(boxes, calib)
    ends = np.where(seen[..., None, None], ends, np.nan)
    in_front = seen.any(axis=1)
    ends[~in_front] = -1.0
    low, high = np.nanmin(ends, axis=(1, 2)), np.nanmax(ends, axis=(1, 2))
    limit = np.array(image_size, dtype=float) - 1
    rectangle = np.concatenate([np.clip(low, 0, limit), np.clip(high, 0, limit)], axis=1)
    visible = in_front & (rectangle[:, 2] > rectangle[:, 0]) & (rectangle[:, 3] > rectangle[:, 1])
    return rectangle, visible


@functools.lru_cache(maxsize=1)
def drives() -> dict[int, tuple[str, int]]:
    """Frame number of the object benchmark -> (name of the recording, picture number in it)."""
    folder = RAW / "devkit" / "mapping"
    order = [int(x) for x in (folder / "train_rand.txt").read_text().replace("\n", "").split(",") if x]
    rows = [line.split() for line in (folder / "train_mapping.txt").read_text().splitlines() if line.strip()]
    return {frame: (rows[r - 1][1].removesuffix("_sync"), int(rows[r - 1][2])) for frame, r in enumerate(order)}


def official_list(name: str) -> list[int]:
    """The usual KITTI lists `train` (3,712 frames) and `val` (3,769 frames)."""
    return [int(x) for x in (RAW / f"{name}.txt").read_text().split()]


@functools.lru_cache(maxsize=1)
def splits() -> dict[str, list[int]]:
    """Three sets of frames without a common drive.

    test  the official validation split, used once at the end
    dev   for every decision: the drives of the official training split, sorted by the number of
          labelled pedestrians and cyclists (then cars, then name); every sixth, from the fourth on
    fit   all other drives of the official training split; the networks learn from them
    """
    train = official_list("train")
    count: dict[str, Counter] = {}
    for frame in train:
        count.setdefault(drives()[frame][0], Counter()).update(labels(frame).name.tolist())
    ranked = sorted(count, key=lambda d: (-(count[d]["Pedestrian"] + count[d]["Cyclist"]), -count[d]["Car"], d))
    dev = set(ranked[3::6])
    return {
        "fit": [f for f in train if drives()[f][0] not in dev],
        "dev": [f for f in train if drives()[f][0] in dev],
        "test": official_list("val"),
    }


def study_frames() -> list[int]:
    """The fixed third of the test frames for the failure study: every third one in the order of the recordings
    (part A of the three parts in study.py)."""
    return sorted(splits()["test"], key=lambda f: drives()[f])[::3]
