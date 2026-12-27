"""Writes results/split.json: which drives are used for what, and how many objects they hold.

python -m scripts.describe_split
"""

import json
from collections import Counter

from fusion3d import kitti
from fusion3d.config import CLASSES, RESULTS
from fusion3d.uncertainty import blocks


def describe(frames: list[int]) -> dict:
    drives = Counter(kitti.drives()[f][0] for f in frames)
    names = Counter(n for f in frames for n in kitti.labels(f).name)
    return {
        "frames": len(frames),
        "drives": len(drives),
        "blocks_of_10_seconds": len(set(blocks(frames))),
        "objects": {c: names[c] for c in CLASSES},
        "names_of_the_drives": sorted(drives),
    }


def main() -> None:
    parts = {**kitti.splits(), "study": kitti.study_frames()}
    result = {name: describe(sorted(frames)) for name, frames in parts.items()}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "split.json").write_text(json.dumps(result, indent=1) + "\n")
    print({k: {n: v for n, v in d.items() if n != "names_of_the_drives"} for k, d in result.items()})


if __name__ == "__main__":
    main()
