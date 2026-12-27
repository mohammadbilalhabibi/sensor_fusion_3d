"""Two questions about the intervals in the README, answered from the stored counts of the test.

    python -m scripts.interval_check

1. The bootstrap needs an average precision (AP) that can be calculated 2,000 times. It looks at 400 score limits and
   not at the limits of the 40 official recall steps. How much does this change? The same for the numbers with and
   without the recording that holds 47 % of the pedestrians, for which the official AP is counted again from the
   stored detections (about 15 minutes).
2. Why is the interval of the car's gain not symmetric? How often does the detector with a camera reach one of the 40
   recall steps more than the detector without one?

Writes results/interval_check.json. I added this after the test; it runs no detector and changes no other result.
"""

import json

import numpy as np

from fusion3d import kitti
from fusion3d.config import CLASSES, RESULTS
from fusion3d.kitti_eval import STEPS, count
from fusion3d.measure import ready, tally
from fusion3d.study import YAW, frames_of
from fusion3d.uncertainty import UnitCounts, break_even, draw
from scripts import one_drive

REPEATS = ("1", "2")
VARIANTS = ("fusion", "robust")
AXIS = np.array([0.0, *YAW])


def gain_curves(variant: str, c: str, official: bool) -> np.ndarray:
    """(repeats, 1 + angles, directions): gain over the LiDAR-only detector on all test frames."""

    def ap(model: str, condition: str) -> float:
        one = tally(model, condition, "all")
        everything = np.ones((1, len(one.counts[c].names)), dtype=int)
        return one.official[c] if official else float(one.counts[c].average_precision(everything)[0])

    return np.array(
        [
            [
                [ap(f"{variant}_{r}", f"yaw_{side * a:+g}" if a else "clean") - ap(f"lidar_{r}", "clean")]
                for a in AXIS
                for side in (1, -1)
            ]
            for r in REPEATS
        ]
    ).reshape(len(REPEATS), len(AXIS), 2)


def angles(gain: np.ndarray) -> list[float]:
    """Angle at which the gain is gone: for the mean, for a turn to the right, to the left, and for every repeat."""
    rows = [gain.mean(axis=(0, 2)), gain[:, :, 0].mean(axis=0), gain[:, :, 1].mean(axis=0), *gain.mean(axis=2)]
    return np.minimum(break_even(AXIS, np.stack(rows)), YAW[-1]).tolist()


def simplified_ap(variant: str, c: str) -> dict:
    fine, official = gain_curves(variant, c, official=False), gain_curves(variant, c, official=True)
    return {
        "healthy_camera": {
            "official": round(float(official[:, 0].mean()), 3),
            "simplified": round(float(fine[:, 0].mean()), 3),
        },
        "largest_difference_of_a_mean_gain_at_any_angle": round(
            float(abs((fine - official).mean(axis=(0, 2))).max()), 3
        ),
        "angle_mean_right_left_repeats": {
            "official": [round(v, 3) for v in angles(official)],
            "simplified": [round(v, 3) for v in angles(fine)],
        },
    }


def one_recording(variant: str) -> dict:
    """The busy recording alone and all other pictures: gain with a healthy camera and angle at which it is gone."""
    busy = [kitti.drives()[frame][0].startswith(one_drive.BUSY) for frame in frames_of("all")]

    def ap(model: str, condition: str) -> np.ndarray:
        """(alone or without it, official or simplified)"""
        pictures, rows = ready(model, condition, "all"), []
        for alone in (True, False):
            part = [picture for picture, b in zip(pictures, busy, strict=True) if b == alone]
            fine = one_drive.counts(model, condition, busy=alone)
            everything = np.ones((1, len(fine.names)), dtype=int)
            official = count(part, one_drive.NAME, 1).average_precision()  # 1: moderate
            rows.append([official, float(fine.average_precision(everything)[0])])
        return np.array(rows)

    gain = np.zeros((len(AXIS), 2, 2))
    for r in REPEATS:
        lidar = ap(f"lidar_{r}", "clean")
        for i, a in enumerate(AXIS):
            names = [f"yaw_{side * a:+g}" for side in (1, -1)] if a else ["clean"]
            gain[i] += (np.mean([ap(f"{variant}_{r}", name) for name in names], axis=0) - lidar) / len(REPEATS)
    rules = ("official", "simplified")
    return {
        part: {
            "healthy_camera": {rule: round(float(gain[0, p, k]), 3) for k, rule in enumerate(rules)},
            "angle_mean": {
                rule: round(min(float(break_even(AXIS, gain[None, :, p, k])[0]), YAW[-1]), 3)
                for k, rule in enumerate(rules)
            },
        }
        for p, part in enumerate(("only_this_recording", "without_it"))
    }


def steps_reached(counts: UnitCounts, draws: np.ndarray) -> np.ndarray:
    """How many of the 40 recall steps count, for every draw; the same rule as in UnitCounts.average_precision."""
    total = np.maximum(draws @ counts.total, 1)
    highest = (draws @ counts.right).max(axis=1) / total
    return ((np.arange(STEPS) / STEPS)[None] <= (highest - 0.5 / total)[:, None]).sum(axis=1)


def recall_steps(c: str) -> list[dict]:
    """The detector with a camera against the one without it, one entry per repeat."""
    result = []
    for r in REPEATS:
        ours, lidar = (tally(f"{v}_{r}", "clean", "all").counts[c] for v in ("fusion", "lidar"))
        draws = draw(len(ours.names))
        a, b = steps_reached(ours, draws), steps_reached(lidar, draws)
        more, fewer = (float(100 * part[1:].mean()) for part in (a > b, a < b))
        result.append(
            {
                "test_set_with_camera": int(a[0]),
                "test_set_without": int(b[0]),
                "draws_with_more_steps_percent": round(more, 1),
                "draws_with_fewer_steps_percent": round(fewer, 1),
            }
        )
    return result


def main() -> None:
    result = {
        "simplified_ap": {v: {c: simplified_ap(v, c) for c in CLASSES} for v in VARIANTS},
        "one_recording": {"recording": one_drive.BUSY, **{v: one_recording(v) for v in VARIANTS}},
        "recall_steps_of_the_camera_detector": {c: recall_steps(c) for c in CLASSES},
    }
    (RESULTS / "interval_check.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
