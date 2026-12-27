"""The statistics of the final test: from stored detections to results/test_clean.json and test_failures.json.

    python -m fusion3d.measure                  all detectors that were run by study.py

Every comparison is made inside one repeat, that means between detectors that continued from the
same weights and saw the same frames. The mean over the repeats is reported together with the
value of every repeat and the 95 % interval of a bootstrap over blocks of 10 seconds.

The interval only covers the choice of the pictures, not the luck of a training: two repeats are too
few to calculate that part. Therefore the camera is only said to harm from a certain angle on if the
interval is below zero for the mean and also in every single repeat.
"""

import argparse
import functools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import CLASSES, RESULTS
from .detections import Detections
from .kitti_eval import DISTANCES, Frame, count, evaluate
from .study import CONDITIONS, SHIFT, TEST, YAW, conditions_for, decision, frames_of, stored, trained
from .train import KINDS
from .uncertainty import UnitCounts, blocks, break_even, count_by_unit, draw, harm_from, interval

REACH = ((0, 15), (15, 30), (30, 50))  # metres
RULE = 2  # number of the counting rule; a new number makes the kept counts of the old rule useless
BUSY = "2011_09_29_drive_0071"  # 47 % of the pedestrians of the test split are in this drive


def rounded(value: float) -> float:
    return round(float(value), 2)


def ready(model: str, condition: str, part: str) -> list[Frame]:
    """Stored detections of a part of the test split together with the labels."""
    found, frames = Detections.load(stored(model, condition)), frames_of(part)
    row = {f: i for i, f in enumerate(found.frames)}
    use = [row[f] for f in frames]
    return Detections(
        frames, *([getattr(found, k)[i] for i in use] for k in ("boxes", "kinds", "scores"))
    ).with_labels()


@dataclass
class Tally:
    """What is needed of one detector under one condition: AP by the official rule and counts per block."""

    official: dict[str, float]  # 3D AP (moderate) of every class
    near: dict[str, float]  # mean AP when the distance between centres decides
    counts: dict[str, UnitCounts]


@functools.lru_cache(maxsize=48)
def read_tally(file: Path, written: int) -> Tally:
    """written: the time stamp of the file, so that a new file is read again."""
    with np.load(file) as f:
        ap = {c: f[f"{c}_ap"] for c in CLASSES}
        rows = {
            c: UnitCounts(f["names"].tolist(), *(f[f"{c}_{k}"] for k in ("right", "false", "total"))) for c in CLASSES
        }
    return Tally({c: float(v[0]) for c, v in ap.items()}, {c: float(v[1]) for c, v in ap.items()}, rows)


def tally(model: str, condition: str, part: str) -> Tally:
    """Computed once and then kept on the disk, because it takes a minute or two."""
    file = TEST / model / "counts" / f"{condition}_{part}_rule{RULE}.npz"
    if not file.exists() or file.stat().st_mtime < stored(model, condition).stat().st_mtime:
        frames, content = ready(model, condition, part), {}
        units = blocks(frames_of(part))
        for c in CLASSES:
            one = count_by_unit(frames, units, c)
            near = np.mean([count(frames, c, 1, "distance", m).average_precision() for m in DISTANCES])
            content |= {f"{c}_right": one.right, f"{c}_false": one.false, f"{c}_total": one.total, "names": one.names}
            content[f"{c}_ap"] = np.array([count(frames, c, 1).average_precision(), near])
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(file.with_suffix(".tmp.npz"), **content)
        file.with_suffix(".tmp.npz").replace(file)
    return read_tally(file, file.stat().st_mtime_ns)


@functools.cache
def curve(model: str, condition: str, part: str, c: str, unit: str = "block") -> np.ndarray:
    """AP of one class on the real data (first value) and on 2,000 draws of blocks or drives."""
    counts = tally(model, condition, part).counts[c]
    counts = counts.by_drive() if unit == "drive" else counts
    return counts.average_precision(draw(len(counts.names)))


def repeats(variant: str, models: list[str]) -> list[str]:
    """The repeats for which this variant and the LiDAR-only detector were both measured."""
    return [m[-1] for m in models if m[:-2] == variant and f"lidar_{m[-1]}" in models]


def gains(variant: str, condition: str, part: str, c: str, models: list[str], unit: str = "block") -> np.ndarray:
    """(repeats, 1 + draws): AP minus the AP of the LiDAR-only detector of the same repeat, which has
    as many lasers but of course no camera that could fail."""
    other = condition if condition.startswith("lasers") else "clean"
    return np.stack(
        [
            curve(f"{variant}_{r}", condition, part, c, unit) - curve(f"lidar_{r}", other, part, c, unit)
            for r in repeats(variant, models)
        ]
    )


def official_gains(variant: str, condition: str, part: str, c: str, models: list[str]) -> list[float]:
    """The same for the AP of the official rule, one value per repeat."""
    other = condition if condition.startswith("lasers") else "clean"
    return [
        tally(f"{variant}_{r}", condition, part).official[c] - tally(f"lidar_{r}", other, part).official[c]
        for r in repeats(variant, models)
    ]


def busy_drive(variant: str, condition: str, part: str, c: str, models: list[str]) -> float:
    """Gain inside the one drive that holds almost half of the pedestrians (mean over the repeats)."""
    values = []
    for r in repeats(variant, models):
        pair = [tally(f"{variant}_{r}", condition, part), tally(f"lidar_{r}", "clean", part)]
        a, b = (t.counts[c].only(BUSY) for t in pair)
        everything = np.ones((1, len(a.names)), dtype=int)
        values.append(a.average_precision(everything)[0] - b.average_precision(everything)[0])
    return rounded(np.mean(values))


def gain_entry(variant: str, condition: str, part: str, c: str, models: list[str]) -> dict:
    official = official_gains(variant, condition, part, c, models)
    entry = {
        "points": rounded(np.mean(official)),
        "repeats": [rounded(v) for v in official],
        "interval": interval(gains(variant, condition, part, c, models).mean(axis=0)[1:]),
    }
    if part == "all":
        entry["interval_drives"] = interval(gains(variant, condition, part, c, models, "drive").mean(axis=0)[1:])
        entry["busy_drive"] = busy_drive(variant, condition, part, c, models)
    return entry


def measure_clean(models: list[str]) -> dict:
    """AP of all detectors on the complete test split, by class, difficulty and distance, and the differences."""
    frames = frames_of("all")
    result: dict = {"frames": len(frames), "blocks": len(set(blocks(frames)))}
    result["drives"] = len({b.split("/")[0] for b in blocks(frames)})
    for model in models:
        found = ready(model, "clean", "all")
        table = evaluate(found, ("3d", "bev", "distance"))
        result.setdefault("average_precision", {})[model] = {
            m: {c: {k: rounded(v) for k, v in levels.items()} for c, levels in classes.items()}
            for m, classes in table.items()
        }
        result.setdefault("average_precision_11_points", {})[model] = {
            c: rounded(count(found, c, 1).average_precision(points=11)) for c in CLASSES
        }
        result.setdefault("by_distance", {})[model] = {
            c: {f"{a}-{b} m": rounded(count(found, c, 1, reach=(a, b)).average_precision()) for a, b in REACH}
            for c in CLASSES
        }
        result.setdefault("interval", {})[model] = {c: interval(curve(model, "clean", "all", c)[1:]) for c in CLASSES}
        print("measured", model, flush=True)
    for variant in ("fusion", "robust"):
        if repeats(variant, models):
            result.setdefault("gain_over_lidar", {})[variant] = {
                c: gain_entry(variant, "clean", "all", c, models) for c in CLASSES
            }
    return result


def sweep(variant: str, kind: str, errors: tuple[float, ...], c: str, models: list[str], side: int = 0) -> np.ndarray:
    """(repeats, 1 + draws, 1 + errors): gain without an error and at every size of the error.
    side: 1 or -1 for one direction, 0 for the mean of both."""
    part = CONDITIONS[f"{kind}_{errors[0]:+g}"].part
    columns = [gains(variant, "clean", part, c, models)]
    for e in errors:
        both = [gains(variant, f"{kind}_{s * e:+g}", part, c, models) for s in ((side,) if side else (1, -1))]
        columns.append(np.mean(both, axis=0))
    return np.stack(columns, axis=2)


def certain_harm(axis: np.ndarray, gain: np.ndarray) -> dict:
    """From which error on the interval is below zero. gain (repeats, 1 + draws, errors)."""
    mean, single = harm_from(axis, gain.mean(axis=0)), [harm_from(axis, g) for g in gain]
    everywhere = None if None in (mean, *single) else max(mean, *single)
    return {"harm_from": everywhere, "harm_from_mean": mean, "harm_from_repeats": single}


def break_even_entry(variant: str, kind: str, errors: tuple[float, ...], c: str, models: list[str]) -> dict:
    """The error at which camera and no camera are equally good. Values beyond the last measured error are cut there."""
    axis = np.array([0.0, *errors])

    def at(gain: np.ndarray) -> np.ndarray:
        return np.minimum(break_even(axis, gain), errors[-1])

    gain = sweep(variant, kind, errors, c, models)
    points = at(gain.mean(axis=0))
    sides = [sweep(variant, kind, errors, c, models, s) for s in (1, -1)]
    return {
        "at": rounded(points[0]),
        "interval": interval(points[1:]),
        "repeats": [rounded(v) for v in at(gain[:, 0])],
        "directions": [rounded(at(side.mean(axis=0)[:1])[0]) for side in sides],
        **certain_harm(axis, gain),
        "harm_from_directions": [certain_harm(axis, side)["harm_from"] for side in sides],
        "largest_measured": errors[-1],
        "gain": [rounded(v) for v in gain.mean(axis=0)[0]],
        "gain_interval": [interval(gain.mean(axis=0)[1:, i]) for i in range(len(axis))],
        "errors": axis.tolist(),
    }


def measure_failures(models: list[str]) -> dict:
    """AP under every failure and the difference to the LiDAR-only detector, and the break-even points."""
    result: dict = {"frames": {part: len(frames_of(part)) for part in ("all", "third")}}
    result["left_out"] = decision()["left_out"]
    for model in models:
        for condition in conditions_for(model):
            t = tally(model, condition, CONDITIONS[condition].part)
            result.setdefault("average_precision", {}).setdefault(model, {})[condition] = {
                c: {"3d": rounded(t.official[c]), "distance": rounded(t.near[c])} for c in CLASSES
            }
    for variant in ("fusion", "robust"):
        if not repeats(variant, models):
            continue
        for condition in conditions_for(variant):
            result.setdefault("gain_over_lidar", {}).setdefault(variant, {})[condition] = {
                c: gain_entry(variant, condition, CONDITIONS[condition].part, c, models) for c in CLASSES
            }
        result["gain_over_lidar"][variant]["clean_third"] = {
            c: gain_entry(variant, "clean", "third", c, models) for c in CLASSES
        }
        for kind, errors in (("yaw", YAW), ("shift", SHIFT)):
            result.setdefault("break_even", {}).setdefault(variant, {})[kind] = {
                c: break_even_entry(variant, kind, errors, c, models) for c in CLASSES
            }
    return result


def prepare_all(models: list[str], processes: int) -> None:
    """Computes the counts of all stored detections, in several processes."""
    jobs = {(m, c, CONDITIONS[c].part) for m in models for c in conditions_for(m)}
    jobs |= {(m, "clean", "third") for m in models}
    with ProcessPoolExecutor(processes) as pool:
        for _ in pool.map(tally, *zip(*sorted(jobs), strict=True)):
            pass


def complete_repeats(models: list[str]) -> list[str]:
    """Only repeats with all three detectors, so that every mean is taken over the same repeats."""
    whole = [r for r in "123456789" if all(f"{kind}_{r}" in models for kind in KINDS)]
    return [m for m in models if m == "baseline" or m[-1] in whole]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--processes", type=int, default=2)
    args = parser.parse_args()
    models = args.models or [
        m for m in [*trained(), "baseline"] if all(stored(m, c).exists() for c in conditions_for(m))
    ]
    unfinished = sorted({*trained(), "baseline"} - set(models))
    if unfinished and not args.models:
        raise SystemExit(f"run fusion3d.study first, these detectors are not complete: {' '.join(unfinished)}")
    models = complete_repeats(models)
    print("detectors with complete results:", *models, flush=True)
    prepare_all(models, args.processes)
    RESULTS.mkdir(exist_ok=True)
    for name, measured in (("test_clean", measure_clean), ("test_failures", measure_failures)):
        content = {"repeats": len(repeats("fusion", models)), **measured(models)}
        (RESULTS / f"{name}.json").write_text(json.dumps(content, indent=1) + "\n")


if __name__ == "__main__":
    main()
