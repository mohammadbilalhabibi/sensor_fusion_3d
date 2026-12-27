"""Copies the sample frames for demo.py from the data folder into examples/.

    python -m scripts.sample_frames

A rule picks them, so that they are not the prettiest ones. The test frames that count show at least one car, one
pedestrian and one cyclist of the level "moderate", but nobody nearer than 20 m and no vehicle nearer than 15 m, so
that faces and number plates cannot be recognised. Every recording is cut into three parts, and the middle one of the
frames in each part is taken.
"""

import shutil

import numpy as np

from fusion3d import kitti
from fusion3d.config import CLASSES, DATA, ROOT
from fusion3d.kitti_eval import COUNTED, LEVELS, prepare, states

FOLDER = ROOT / "examples"
FILES = ("compact/points/{}.npy", "compact/images/{}.jpg", "raw/training/calib/{}.txt", "raw/training/label_2/{}.txt")


def shows_all_classes(frame: int) -> bool:
    objects = kitti.labels(frame)
    (one,) = prepare([objects], [objects[:0]])
    return all((states(one, c, LEVELS.index("moderate"))[0] == COUNTED).any() for c in CLASSES)


def far_enough(frame: int) -> bool:
    objects = kitti.labels(frame)
    objects = objects[objects.name != "DontCare"]
    boxes = kitti.boxes_to_lidar(objects, kitti.calibration(frame))
    people = np.isin(objects.name, ("Pedestrian", "Person_sitting", "Cyclist"))
    return bool((np.hypot(boxes[:, 0], boxes[:, 1]) >= np.where(people, 20, 15)).all())


def chosen() -> list[int]:
    by_drive: dict[str, list[int]] = {}
    for frame in sorted(kitti.splits()["test"], key=kitti.drives().get):
        if shows_all_classes(frame) and far_enough(frame):
            by_drive.setdefault(kitti.drives()[frame][0], []).append(frame)
    return sorted({frames[len(frames) * k // 6] for frames in by_drive.values() for k in (1, 3, 5)})


def main() -> None:
    for frame in chosen():
        for file in FILES:
            name = file.format(f"{frame:06d}")
            (FOLDER / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(DATA / name, FOLDER / name)
        print(f"{frame:06d}")


if __name__ == "__main__":
    main()
