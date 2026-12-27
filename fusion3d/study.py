"""Runs the finished detectors on the test split, with healthy and with broken sensors.

    python -m fusion3d.study               all detectors; continues after an interruption
    python -m fusion3d.study --models fusion_1 robust_1

A wrong angle of the camera is tested on the complete test split (3,769 frames), all other failures
on every third of its frames (1,257). results/test_log.json notes when which weights saw the test
data. The numbers are computed afterwards in measure.py.
"""

import argparse
import json
import math
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from . import baseline, kitti
from .camera import CameraPainter, Mounting
from .config import DETECTIONS, RESULTS, SCORES, WEIGHTS
from .dataset import Painter, available, no_camera
from .detections import detect_many
from .runtime import FastDetector
from .targets import Decoding
from .train import KINDS, NOT_FINISHED, checksum, load_model
from .watch import RepairedPainter

TEST = DETECTIONS / "test"
YAW = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0)  # degrees, to both sides
SHIFT = (0.1, 0.2, 0.5)  # metres, to both sides
BROKEN = ("late_100", "late_300", "frozen", "black", "noise", "blurred", "dark", "bright")
LATE = ("late_100", "late_300")  # they need pictures from an extra archive
NEEDS_ALL = ("frozen", "repaired")  # they look at earlier pictures of the same drive in the complete test split
LASERS = (32, 16, 8)
TOGETHER = 3  # conditions that are computed and stored together


@dataclass(frozen=True)
class Condition:
    """What is broken, and on which part of the test split it is tested."""

    pictures: str = "clean"
    yaw: float = 0.0
    shift: float = 0.0
    off: bool = False
    lasers: int = 64
    repaired: bool = False  # the check in watch.py corrects the angle first
    part: str = "third"

    def painter(self) -> Painter:
        if self.repaired:
            return RepairedPainter(self.yaw)
        return CameraPainter(self.pictures, Mounting(yaw=self.yaw, shift=(self.shift, 0.0, 0.0)), self.off)


CONDITIONS = {
    "clean": Condition(part="all"),
    "off": Condition(off=True, part="all"),
    **{f"yaw_{side * a:+g}": Condition(yaw=side * a, part="all") for a in YAW for side in (1, -1)},
    **{f"repaired_{a:+g}": Condition(yaw=a, repaired=True, part="all") for a in (0.0, 3.0, -3.0)},
    **{f"shift_{side * m:+g}": Condition(shift=side * m) for m in SHIFT for side in (1, -1)},
    **{p: Condition(pictures=p) for p in BROKEN},
    **{f"lasers_{n}": Condition(lasers=n) for n in LASERS},
}


def thirds() -> dict[str, list[int]]:
    """The test split in three equal parts: every third picture in the order of the recordings."""
    frames = sorted(kitti.splits()["test"], key=lambda f: kitti.drives()[f])
    return {name: sorted(frames[i::3]) for i, name in enumerate("ABC")}


def decision() -> dict:
    """What is tested, written once by scripts/decide_test.py before the first test; without a decision: everything."""
    file = RESULTS / "test_plan.json"
    plan = json.loads(file.read_text()) if file.exists() else {}
    return plan.get("decision", {"thirds": ["A", "B", "C"], "left_out": []})


def frames_of(part: str) -> list[int]:
    """part: "third" is always part A, "all" are the parts that were chosen in decision()."""
    parts = thirds()
    return parts["A"] if part == "third" else sorted(f for name in decision()["thirds"] for f in parts[name])


def uses_camera(model: str) -> bool:
    return not model.startswith(("lidar", "baseline"))


def conditions_for(model: str) -> list[str]:
    """A camera failure changes nothing for a detector that does not use the camera."""
    tested = [c for c in CONDITIONS if c not in decision()["left_out"]]
    return [c for c in tested if uses_camera(model) or c == "clean" or c.startswith("lasers")]


def trained() -> list[str]:
    """The published weights, for example lidar_1, fusion_1, robust_1, lidar_2, ..."""
    names = sorted(p.stem for p in WEIGHTS.glob("*.pt") if re.fullmatch(f"({'|'.join(KINDS)})_\\d", p.stem))
    return sorted(names, key=lambda n: n[-1])


def stored(model: str, condition: str) -> Path:
    return TEST / model / f"{condition}.npz"


def note(model: str, path: Path) -> None:
    """Writes down which weights saw the test data. Other weights or settings under the same name are refused."""
    file, own = RESULTS / "test_log.json", {"sha256": checksum(path), "decoding": asdict(Decoding())}
    log = json.loads(file.read_text()) if file.exists() else {}
    if any(log.get(model, own)[k] != v for k, v in own.items()):
        raise SystemExit(f"the test data was already used with other weights or settings for '{model}', see {file}")
    log.setdefault(model, own | {"first_use": time.strftime("%Y-%m-%d %H:%M")})
    file.write_text(json.dumps(log, indent=1) + "\n")


def check_files(conditions: list[str]) -> None:
    """Stops before the long work begins if points or image scores are missing or come from another image network."""
    problems, network = [], checksum(WEIGHTS / "image_network.pt")
    for folder in sorted({CONDITIONS[c].pictures for c in conditions if not CONDITIONS[c].off}):
        frames = {f for c in conditions if CONDITIONS[c].pictures == folder for f in frames_of(CONDITIONS[c].part)}
        missing = sum(not (SCORES / folder / f"{f:06d}.npy").exists() for f in frames)
        stamp = SCORES / folder / "network.txt"
        if missing or not stamp.exists() or stamp.read_text() != network:
            problems.append(f"scores/{folder}: {missing} of {len(frames)} files missing, or from another image network")
    frames = {f for c in conditions for f in frames_of(CONDITIONS[c].part)}
    if len(available(sorted(frames))) < len(frames):
        problems.append(f"points: only {len(available(sorted(frames)))} of {len(frames)} frames")
    if problems:
        raise SystemExit("not everything is there yet:\n" + "\n".join(problems))


def run_baseline() -> None:
    for c in conditions_for("baseline"):
        if not stored("baseline", c).exists():
            baseline.run(frames_of(CONDITIONS[c].part), lasers=CONDITIONS[c].lasers).save(stored("baseline", c))


def run(names: list[str], workers: int = 3, minutes: float = math.inf, later: tuple[str, ...] = ()) -> bool:
    """Runs networks that share the same conditions side by side and stores what they find. False: no time left.
    later: conditions that are not computed this time."""
    begin = time.time()
    todo: dict[tuple, list[str]] = {}
    for c in [c for c in conditions_for(names[0]) if not c.startswith(later or "-")]:
        if missing := tuple(n for n in names if not stored(n, c).exists()):
            todo.setdefault((CONDITIONS[c].part, CONDITIONS[c].lasers, missing), []).append(c)
    if todo:
        check_files([c for same in todo.values() for c in same])
    for name in [*names, "image_network"] if uses_camera(names[0]) else names:
        note(name, WEIGHTS / f"{name}.pt")
    if not todo:
        return True
    models = {n: FastDetector(load_model(WEIGHTS / f"{n}.pt")) for n in names if any(n in key[2] for key in todo)}
    longest = 0.0
    for (part, lasers, missing), same in sorted(todo.items()):
        for i in range(0, len(same), TOGETHER):
            if time.time() - begin + 1.2 * longest > 60 * minutes:
                return False
            group, start = same[i : i + TOGETHER], time.time()
            painters = [CONDITIONS[c].painter() if uses_camera(names[0]) else no_camera for c in group]
            found = detect_many([models[n] for n in missing], frames_of(part), painters, lasers, workers=workers)
            for name, own in zip(missing, found, strict=True):
                for c, one in zip(group, own, strict=True):
                    one.save(stored(name, c))
            longest = max(longest, time.time() - start)
            words = f"{', '.join(missing)}: {' '.join(group)} in {time.time() - start:.0f} s"
            print(f"{time.strftime('%H:%M')} {words}", flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", help="default: all published weights and the detector without learning")
    parser.add_argument("--workers", type=int, default=3, help="frames that are computed at the same time")
    parser.add_argument("--minutes", type=float, default=math.inf, help="stop in time (exit code 98)")
    parser.add_argument("--later", nargs="+", default=[], help="failures that are not computed this time, e.g. frozen")
    args = parser.parse_args()
    if not (RESULTS / "test_plan.json").exists() or "time" not in decision():
        raise SystemExit("write down first which frames are tested: python -m scripts.decide_test --write")
    if not (RESULTS / "prediction.json").exists():
        raise SystemExit("write down the prediction first: python -m fusion3d.predict")
    torch.set_num_threads(1)
    RESULTS.mkdir(exist_ok=True)
    begin, names = time.time(), args.models or [*trained(), "baseline"]
    for group in ([n for n in names if n.startswith("lidar")], [n for n in names if uses_camera(n)]):
        left = args.minutes - (time.time() - begin) / 60
        if group and not run(group, args.workers, left, tuple(args.later)):
            print("time is over, the same command continues", flush=True)
            sys.exit(NOT_FINISHED)
    if "baseline" in names:
        run_baseline()


if __name__ == "__main__":
    main()
