"""When is it better to switch the camera of a detector off? Two comparisons with the switched-off camera.

    python -m scripts.camera_off

1. Broken pictures: the switched-off camera was tested on all test frames, the broken pictures only on every third one.
   Here both are compared on the same 1,257 frames.
2. A turned camera: from which angle on is the same detector better with its camera off? The angles in the README have
   another reference, a detector that was trained without a camera.

Writes results/camera_off.json. I added this after the test; it runs no detector and changes no other result.
"""

import json

import numpy as np

from fusion3d.config import CLASSES, RESULTS
from fusion3d.measure import curve, tally
from fusion3d.study import BROKEN, YAW
from fusion3d.uncertainty import break_even, interval

REPEATS = ("1", "2")
VARIANTS = ("fusion", "robust")


def against(variant: str, condition: str, other: str, reference: str, c: str) -> dict:
    """AP of a detector under a condition minus the AP of another one, both on the same frames. The values follow the
    official rule and the interval comes from the counts per block, like in fusion3d.measure."""
    points, draws = [], []
    for r in REPEATS:
        ours, theirs = (f"{variant}_{r}", condition, "third"), (f"{other}_{r}", reference, "third")
        points.append(tally(*ours).official[c] - tally(*theirs).official[c])
        draws.append(curve(*ours, c)[1:] - curve(*theirs, c)[1:])
    return {
        "value": round(float(np.mean(points)), 2),
        "interval": interval(np.mean(draws, axis=0)),
        "repeats": [round(float(v), 2) for v in points],
    }


def better_off_from(variant: str, c: str) -> dict:
    """The angle at which a turned camera and a switched-off camera are equally good for the same detector (mean of a
    turn to the right and to the left, all test frames), read like the angle at which the gain is gone."""

    def without_camera(r: str, condition: str) -> np.ndarray:
        return curve(f"{variant}_{r}", condition, "all", c) - curve(f"{variant}_{r}", "off", "all", c)

    columns = [np.stack([without_camera(r, "clean") for r in REPEATS])]
    for angle in YAW:
        both = [np.stack([without_camera(r, f"yaw_{side * angle:+g}") for r in REPEATS]) for side in (1, -1)]
        columns.append(np.mean(both, axis=0))
    advantage, axis = np.stack(columns, axis=2), np.array([0.0, *YAW])  # (repeats, 1 + draws, 1 + angles)
    at = np.minimum(break_even(axis, advantage.mean(axis=0)), YAW[-1])
    return {
        "degrees": round(float(at[0]), 2),
        "interval": interval(at[1:]),
        "repeats": [round(float(min(v, YAW[-1])), 2) for v in break_even(axis, advantage[:, 0])],
    }


def main() -> None:
    result: dict = {"frames": "broken pictures: every third test frame, 1,257; turned camera: all 3,769"}
    for variant in VARIANTS:
        result[variant] = {
            "off_minus_lidar_only": {c: against(variant, "off", "lidar", "clean", c) for c in CLASSES},
            **{f"{p}_minus_off": {c: against(variant, p, variant, "off", c) for c in CLASSES} for p in BROKEN},
            "turned_camera_worse_than_off_from": {c: better_off_from(variant, c) for c in CLASSES},
        }
    (RESULTS / "camera_off.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
