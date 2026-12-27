"""A small made-up data set in KITTI format, so that all tests run without a download."""

import atexit
import os
import shutil
import tempfile
from pathlib import Path

DATA = Path(tempfile.mkdtemp(prefix="fusion3d_"))
atexit.register(shutil.rmtree, DATA, ignore_errors=True)
os.environ["FUSION3D_DATA"] = str(DATA)  # must be set before fusion3d is imported

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from fusion3d import kitti  # noqa: E402
from fusion3d.convert import convert  # noqa: E402

IMAGE = (1242, 375)
CALIBRATION = """P0: 721.5 0 609.6 0 0 721.5 172.9 0 0 0 1 0
P1: 721.5 0 609.6 -387.6 0 721.5 172.9 0 0 0 1 0
P2: 721.5 0 609.6 44.86 0 721.5 172.9 0.2164 0 0 1 0.002746
P3: 721.5 0 609.6 -339.5 0 721.5 172.9 2.2 0 0 1 0.00273
R0_rect: 0.9999239 0.00983776 -0.007445048 -0.009869795 0.9999421 -0.004278459 0.007402527 0.004351614 0.9999631
Tr_velo_to_cam: 0.007533745 -0.9999714 -0.000616602 -0.004069766 0.01480249 0.0007280733 -0.9998902 -0.07631618 0.9998621 0.00752379 0.01480755 -0.2717806
Tr_imu_to_velo: 1 0 0 0 0 1 0 0 0 0 1 0
"""  # noqa: E501
SIZES = {"Car": (3.9, 1.6, 1.5), "Pedestrian": (0.8, 0.6, 1.75), "Cyclist": (1.75, 0.6, 1.75), "Van": (5.0, 1.9, 2.1)}
ROAD = -1.73


def surface(box: np.ndarray, number: int, rng: np.random.Generator) -> np.ndarray:
    """Points on the sides and the top of a box."""
    at = rng.uniform(-0.5, 0.5, (number, 3))
    side = rng.integers(0, 5, number)
    for axis, low in ((0, 0), (1, 2)):
        for k in (0, 1):
            at[side == low + k, axis] = k - 0.5
    at[side == 4, 2] = 0.5
    c, s = np.cos(box[6]), np.sin(box[6])
    x, y, z = (at * box[3:6]).T
    return np.stack([c * x - s * y, s * x + c * y, z], axis=1) + box[:3]


def street(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Raw LiDAR points (n, 4) in the order of a real file, boxes and names of one frame."""
    names, boxes = ["Car", "Car", "Pedestrian", "Cyclist", "Van"], []
    for i, name in enumerate(names):
        length, width, height = SIZES[name]
        boxes.append(
            [
                9 + 6 * i + rng.uniform(-1, 1),
                rng.uniform(-1, 1) * (2 + i),
                ROAD + height / 2,
                length,
                width,
                height,
                rng.uniform(-3, 3),
            ]
        )
    boxes = np.array(boxes)
    parts = [surface(b, int(12000 / b[0] ** 1.3), rng) for b in boxes]
    away, around = rng.uniform(4, 50, 20000), rng.uniform(0, 2 * np.pi, 20000)
    parts.append(
        np.stack(
            [away * np.cos(around), away * np.sin(around), np.full(20000, ROAD) + rng.normal(0, 0.02, 20000)], axis=1
        )
    )
    level = np.radians(2 - (np.arange(64).repeat(24) + 0.5) / 64 * 26.8)  # every laser sees something
    around = np.tile(np.linspace(0.01, 6.2, 24), 64)
    parts.append(np.stack([45 * np.cos(around), 45 * np.sin(around), 45 * np.tan(level)], axis=1))
    points = np.concatenate(parts)
    up = np.degrees(np.arctan2(points[:, 2], np.hypot(points[:, 0], points[:, 1])))
    laser = np.clip(((2 - up) / 26.8 * 64).astype(int), 0, 63)
    turn = np.mod(np.arctan2(points[:, 1], points[:, 0]), 2 * np.pi)
    order = np.lexsort((turn, laser))
    grey = np.concatenate([np.full(len(p), 0.1 + 0.15 * i) for i, p in enumerate(parts)])
    return np.column_stack([points, grey])[order].astype(np.float32), boxes, names


@pytest.fixture(scope="session")
def world() -> list[int]:
    """Writes 12 frames of six drives and converts them; returns the numbers of the training frames."""
    raw = DATA / "raw"
    for folder in ("training/calib", "training/label_2", "training/velodyne", "training/image_2", "devkit/mapping"):
        (raw / folder).mkdir(parents=True, exist_ok=True)
    for frame in range(12):
        rng, name = np.random.default_rng(frame), f"{frame:06d}"
        points, boxes, names = street(rng)
        points.tofile(raw / "training/velodyne" / f"{name}.bin")
        (raw / "training/calib" / f"{name}.txt").write_text(CALIBRATION)
        calib = kitti.calibration(frame)
        objects = kitti.boxes_to_objects(boxes, np.array(names, dtype=object), np.ones(len(boxes)), calib, IMAGE)
        lines = [line.rsplit(" ", 1)[0] for line in objects.format().splitlines()]  # labels have no score
        lines.append("DontCare -1 -1 -10 1100.00 160.00 1150.00 190.00 -1 -1 -1 -1000 -1000 -1000 -10")
        (raw / "training/label_2" / f"{name}.txt").write_text("\n".join(lines) + "\n")
        picture = np.full((IMAGE[1], IMAGE[0], 3), 90, dtype=np.uint8)
        for (left, top, right, bottom), n in zip(objects.box2d.astype(int), objects.name, strict=True):
            cv2.rectangle(
                picture,
                (left, top),
                (right, bottom),
                {"Car": (200, 40, 40), "Van": (160, 60, 60)}.get(n, (40, 40, 200)),
                -1,
            )
        cv2.imwrite(str(raw / "training/image_2" / f"{name}.png"), picture)
    (raw / "devkit/mapping/train_rand.txt").write_text(",".join(str(i + 1) for i in range(12)))
    (raw / "devkit/mapping/train_mapping.txt").write_text(
        "\n".join(f"2011_09_26 2011_09_26_drive_{i // 2:04d}_sync {10 * i:010d}" for i in range(12))
    )
    (raw / "train.txt").write_text("\n".join(f"{i:06d}" for i in range(8)))
    (raw / "val.txt").write_text("\n".join(f"{i:06d}" for i in range(8, 12)))
    for frame in range(12):
        convert(frame)
    return list(range(8))
