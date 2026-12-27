"""How much of the result for pedestrians comes from one recording? It holds 47 % of them.

    python -m scripts.one_drive

Repeats the calculation of fusion3d.measure without the pictures of this recording, and once more with all pictures but
with whole recordings drawn in the bootstrap. Writes results/without_one_drive.json. I added this after the test; it
uses the stored counts and changes no other result.
"""

import json
from collections.abc import Callable

import numpy as np

from fusion3d.config import RESULTS
from fusion3d.measure import BUSY, certain_harm, tally
from fusion3d.study import YAW
from fusion3d.uncertainty import UnitCounts, break_even, draw, interval

NAME = "Pedestrian"
REPEATS = ("1", "2")
VARIANTS = ("fusion", "robust")
AXIS = np.array([0.0, *YAW])


def counts(model: str, condition: str, busy: bool = False) -> UnitCounts:
    """The stored counts of all blocks that do not belong to the busy recording (or, with busy, that do)."""
    every = tally(model, condition, "all").counts[NAME]
    use = [i for i, name in enumerate(every.names) if name.startswith(BUSY) == busy]
    return UnitCounts([every.names[i] for i in use], every.right[use], every.false[use], every.total[use])


def by_recording(model: str, condition: str) -> UnitCounts:
    """The stored counts of all pictures, added up for whole recordings."""
    return tally(model, condition, "all").counts[NAME].by_drive()


def gains(variant: str, read: Callable[[str, str], UnitCounts]) -> np.ndarray:
    """(repeats, 1 + draws, 1 + angles): AP minus the AP of the LiDAR-only detector, on the real data (first value) and
    on 2,000 draws; for every angle the mean of a turn to the right and to the left."""

    def gain(repeat: str, condition: str) -> np.ndarray:
        ours, lidar = read(f"{variant}_{repeat}", condition), read(f"lidar_{repeat}", "clean")
        draws = draw(len(ours.names))
        return ours.average_precision(draws) - lidar.average_precision(draws)

    columns = [np.stack([gain(r, "clean") for r in REPEATS])]
    for angle in YAW:
        both = [np.stack([gain(r, f"yaw_{side * angle:+g}") for r in REPEATS]) for side in (1, -1)]
        columns.append(np.mean(both, axis=0))
    return np.stack(columns, axis=2)


def limits(gain: np.ndarray) -> np.ndarray:
    """The angle at which the gain is gone, for every row; at most the largest angle that was tested."""
    return np.minimum(break_even(AXIS, gain), YAW[-1])


def whole_recordings(variant: str) -> dict:
    mean = gains(variant, by_recording).mean(axis=0)
    return {"gain_interval": interval(mean[1:, 0]), "break_even_interval": interval(limits(mean)[1:])}


def without(variant: str) -> dict:
    single = gains(variant, counts)
    mean = single.mean(axis=0)
    at = limits(mean)
    return {
        "gain": round(float(mean[0, 0]), 2),
        "gain_repeats": [round(float(v), 2) for v in single[:, 0, 0]],
        "gain_interval": interval(mean[1:, 0]),
        "break_even": round(float(at[0]), 2),
        "break_even_repeats": [round(float(v), 2) for v in limits(single[:, 0])],
        "break_even_interval": interval(at[1:]),
        **certain_harm(AXIS, single),
    }


def main() -> None:
    every, rest = tally("lidar_1", "clean", "all").counts[NAME], counts("lidar_1", "clean")
    result = {
        "recording": BUSY,
        "class": NAME,
        "moderate_objects": {"all": int(every.total.sum()), "without": int(rest.total.sum())},
        "blocks": {"all": len(every.names), "without": len(rest.names)},
        **{variant: without(variant) for variant in VARIANTS},
        "all_pictures_but_whole_recordings_drawn": {variant: whole_recordings(variant) for variant in VARIANTS},
    }
    (RESULTS / "without_one_drive.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
