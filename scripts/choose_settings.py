"""Chooses the few settings that are not learned, on the development frames, before any test.

    python -m scripts.choose_settings --part decoding --run base_1    how answers become a list of objects
    python -m scripts.choose_settings --part rules                    the detector without learning

Every combination and its result is written to results/settings.json. The decoding is chosen with the LiDAR-only
network from which a repeat begins, so that no detector of the comparison gets settings made for it. The winner is
copied into the defaults of Decoding and Rules in the code; a test checks that they agree.
"""

import argparse
import itertools
import json
import time
from collections.abc import Iterator
from dataclasses import asdict

import torch

from fusion3d import kitti
from fusion3d.baseline import Rules
from fusion3d.baseline import run as run_rules
from fusion3d.config import CLASSES, RESULTS, RUNS
from fusion3d.dataset import available, batch, load_scene, network_inputs
from fusion3d.detections import Detections
from fusion3d.kitti_eval import count
from fusion3d.runtime import FastDetector
from fusion3d.targets import Decoding, decode
from fusion3d.train import load_model

FILE = RESULTS / "settings.json"


def precision(found: Detections) -> dict[str, float]:
    """3D AP (moderate) of the three classes and their mean."""
    ready = found.with_labels()
    values = {c: count(ready, c, 1).average_precision() for c in CLASSES}
    return {c: round(v, 2) for c, v in values.items()} | {"mean": round(sum(values.values()) / len(values), 2)}


def decodings() -> list[Decoding]:
    return [Decoding(lowest=a, fit_power=b) for a, b in itertools.product((0.04, 0.08, 0.15), (0.0, 0.25, 0.5, 0.75))]


def try_decodings(run: str, frames: list[int]) -> Iterator[tuple[Decoding, Detections]]:
    detector, choices = FastDetector(load_model(RUNS / run / "last.pt")), decodings()
    found = [Detections() for _ in choices]
    for frame in frames:
        scene = load_scene(frame)
        heat, box = detector(*batch([network_inputs(scene.points, scene.paint)]))
        for one, how in zip(found, choices, strict=True):
            one.add(frame, *decode(heat[0].numpy(), box[0].numpy(), how))
    yield from zip(choices, found, strict=True)


def try_rules(frames: list[int]) -> Iterator[tuple[Rules, Detections]]:
    for cell, above, fewest in itertools.product((0.2, 0.3), (0.2, 0.3), (8, 15)):
        rules = Rules(cell, above, fewest)
        yield rules, run_rules(frames, rules)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=("decoding", "rules"), required=True)
    parser.add_argument("--run", default="base_1", help="training whose weights are used")
    parser.add_argument("--every", type=int, default=1, help="use only every n-th development frame")
    parser.add_argument("--try-out", action="store_true", help="only print the values")
    args = parser.parse_args()
    if (RESULTS / "test_log.json").exists() and not args.try_out:
        raise SystemExit("the test data was already used, the settings are fixed")
    torch.set_num_threads(2)
    frames = available(kitti.splits()["dev"])[:: args.every]
    tries = try_rules(frames) if args.part == "rules" else try_decodings(args.run, frames)
    rows = []
    for settings, found in tries:
        rows.append({"settings": asdict(settings), "ap": precision(found)})
        print(rows[-1], flush=True)
    now = asdict(Rules() if args.part == "rules" else Decoding())
    best = max(rows, key=lambda row: (row["ap"]["mean"], row["settings"] == now))  # the present settings win a draw
    print("best:", best, "| in the code:", next((r for r in rows if r["settings"] == now), "not tried"))
    if not args.try_out:
        content = json.loads(FILE.read_text()) if FILE.exists() else {}
        entry = {
            "frames": len(frames),
            "time": time.strftime("%Y-%m-%d %H:%M"),
            "best": best["settings"],
            "tried": rows,
        }
        if args.part == "decoding":
            entry["network"] = args.run
        FILE.write_text(json.dumps(content | {args.part: entry}, indent=1) + "\n")


if __name__ == "__main__":
    main()
