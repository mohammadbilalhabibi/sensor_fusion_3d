"""A prediction, written down before the detectors are tested: which angle error is too much?

    python -m fusion3d.predict          writes results/prediction.json once and never overwrites it

It needs no detector, only the image scores of the fitting frames. The rule: with a correct angle
the points of a pedestrian get the answer "person" from the image. If the camera is turned, more and
more of them get the answer of the background next to the person. When less than half of the score
is left, the camera speaks against the object, and it would be better to have no camera.
"""

import argparse
import json
import time
from dataclasses import dataclass, field

import numpy as np

from . import kitti
from .camera import KINDS, CameraPainter, Mounting, stored_scores
from .config import CLASSES, RESULTS, SCORES
from .convert import read_points
from .dataset import available
from .geometry import points_in_box
from .kitti_eval import MAX_OCCLUSION, MAX_TRUNCATION, MIN_HEIGHT

RIGHT = {"Car": ("car", "other vehicle"), "Pedestrian": ("person",), "Cyclist": ("person", "cyclist")}
ANGLES = np.round(np.arange(-10, 10.01, 0.25), 2)  # degrees
REACH = ((0, 15), (15, 30), (30, 50))  # metres
FEWEST = 5  # LiDAR points on an object


@dataclass
class Objects:
    """One row per labelled object: distance and mean score of the right kinds at every angle."""

    away: list[float] = field(default_factory=list)
    score: list[np.ndarray] = field(default_factory=list)


def collect(frames: list[int]) -> dict[str, Objects]:
    """Looks up the scores of all objects that count as "moderate" in the metric."""
    painters, found = [CameraPainter(mounting=Mounting(yaw=a)) for a in ANGLES], {c: Objects() for c in CLASSES}
    for frame in frames:
        o = kitti.labels(frame)
        high = o.box2d[:, 3] - o.box2d[:, 1] > MIN_HEIGHT[1]
        o = o[np.isin(o.name, CLASSES) & high & (o.occlusion <= MAX_OCCLUSION[1]) & (o.truncation <= MAX_TRUNCATION[1])]
        if not len(o):
            continue
        points, boxes = read_points(frame), kitti.boxes_to_lidar(o, kitti.calibration(frame))
        own = [np.flatnonzero(points_in_box(points, box)) for box in boxes]
        scores, together = stored_scores(frame), points[np.concatenate(own)]
        seen = np.stack([p(frame, together, scores) for p in painters])  # (angles, points of all objects, kinds)
        ends = np.cumsum([len(i) for i in own])
        for name, box, end, i in zip(o.name, boxes, ends, own, strict=True):
            if len(i) >= FEWEST:
                columns = [KINDS.index(k) for k in RIGHT[name]]
                found[name].away.append(float(np.hypot(box[0], box[1])))
                found[name].score.append(seen[:, end - len(i) : end, columns].sum(axis=2).mean(axis=1))
    return found


def half_angle(curve: np.ndarray) -> float | None:
    """Where the mean of both directions falls below half of its value at 0 degrees."""
    zero = int(np.flatnonzero(ANGLES == 0)[0])
    both = (curve[zero:] + curve[zero::-1]) / 2
    below = np.flatnonzero(both < both[0] / 2)
    if not len(below):
        return None
    i = below[0]
    share = (both[i - 1] - both[0] / 2) / (both[i - 1] - both[i])
    return round(float(ANGLES[zero + i - 1] + share * (ANGLES[zero + i] - ANGLES[zero + i - 1])), 2)


def summary(o: Objects) -> dict:
    away, score = np.array(o.away), np.array(o.score).reshape(-1, len(ANGLES))
    result = {"objects": len(away), "break_even": half_angle(score.mean(axis=0)), "score": score.mean(axis=0)}
    result["best_angle"] = float(ANGLES[score.mean(axis=0).argmax()])
    for a, b in REACH:
        near = (away >= a) & (away < b)
        if near.sum() >= 20:
            result[f"{a}-{b} m"] = {"objects": int(near.sum()), "break_even": half_angle(score[near].mean(axis=0))}
    return {k: np.round(v, 3).tolist() if isinstance(v, np.ndarray) else v for k, v in result.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--try-out", action="store_true", help="only print the numbers")
    args = parser.parse_args()
    file = RESULTS / "prediction.json"
    if file.exists() and not args.try_out:
        raise SystemExit(f"{file} exists; a prediction is made only once")
    if (RESULTS / "test_log.json").exists() and not args.try_out:
        raise SystemExit("the detectors have already seen the test data, it is too late for a prediction")
    frames = [f for f in available(kitti.splits()["fit"]) if (SCORES / "clean" / f"{f:06d}.npy").exists()]
    result = {
        "written": time.strftime("%Y-%m-%d %H:%M"),
        "rule": "break-even where the points of an object keep half of their score for the right kind",
        "fitting_frames": len(frames),
        "angles": ANGLES.tolist(),
        "classes": {c: summary(o) for c, o in collect(frames).items()},
    }
    print(json.dumps(result, indent=1))
    if not args.try_out:
        RESULTS.mkdir(exist_ok=True)
        file.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
