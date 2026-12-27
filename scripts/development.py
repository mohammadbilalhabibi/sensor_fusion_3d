"""What does the healthy camera bring on the development frames?

    python -m scripts.development

Runs the six trained detectors on the 472 development frames (not on the test frames) and calculates the gain of the
camera like fusion3d.measure. Writes results/development.json. I added this after the test. The weights of repeat 2 are
not part of the repository, so they have to be trained first; without them only repeat 1 is calculated.
"""

import json

import numpy as np
import torch

from fusion3d import kitti
from fusion3d.camera import CameraPainter
from fusion3d.config import CLASSES, DATA, RESULTS, WEIGHTS
from fusion3d.dataset import available, no_camera
from fusion3d.detections import Detections, detect
from fusion3d.kitti_eval import Frame, count
from fusion3d.runtime import FastDetector
from fusion3d.train import load_model
from fusion3d.uncertainty import blocks, count_by_unit, draw, interval

FOUND = DATA / "detections" / "development"
VARIANTS = ("fusion", "robust")


def found_by(name: str, frames: list[int]) -> list[Frame]:
    """The detections of one detector together with the labels; they are computed once and then kept."""
    file = FOUND / f"{name}.npz"
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        painter = no_camera if name.startswith("lidar") else CameraPainter()
        detect(FastDetector(load_model(WEIGHTS / f"{name}.pt")), frames, painter).save(file)
        print("ready:", name, flush=True)
    found = Detections.load(file)
    if found.frames != frames:
        raise SystemExit(f"{file} holds other frames, delete it first")
    return found.with_labels()


def summary(found: dict[str, list[Frame]], frames: list[int], repeats: list[str]) -> dict:
    """AP of every detector, and the gain over the LiDAR-only detector of the same repeat with its 95 % interval."""
    units = blocks(frames)
    recording = np.array([u.split("/")[0] for u in units])
    draws = draw(len(set(units)))
    result: dict = {"frames": len(frames), "recordings": len(set(recording)), "blocks": len(set(units)), "classes": {}}
    for c in CLASSES:
        counts = {name: count(one, c, 1) for name, one in found.items()}
        ap = {name: one.average_precision() for name, one in counts.items()}
        drawn = {name: count_by_unit(one, units, c).average_precision(draws)[1:] for name, one in found.items()}
        labels = next(iter(counts.values())).total
        entry = {
            "labels": int(labels.sum()),
            "recordings_with_labels": len(set(recording[labels > 0])),
            "average_precision": {name: round(v, 2) for name, v in ap.items()},
        }
        for variant in VARIANTS:
            single = [ap[f"{variant}_{r}"] - ap[f"lidar_{r}"] for r in repeats]
            mean = np.mean([drawn[f"{variant}_{r}"] - drawn[f"lidar_{r}"] for r in repeats], axis=0)
            entry[f"gain_{variant}"] = {
                "points": round(float(np.mean(single)), 2),
                "repeats": [round(v, 2) for v in single],
                "interval": interval(mean),
            }
        result["classes"][c] = entry
    return result


def main() -> None:
    torch.set_num_threads(2)
    frames = available(kitti.splits()["dev"])
    names = [f"{v}_{r}" for r in ("1", "2") for v in ("lidar", *VARIANTS)]
    names = [n for n in names if (WEIGHTS / f"{n}.pt").exists()]
    found = {name: found_by(name, frames) for name in names}
    result = summary(found, frames, sorted({n[-1] for n in names}))
    (RESULTS / "development.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
