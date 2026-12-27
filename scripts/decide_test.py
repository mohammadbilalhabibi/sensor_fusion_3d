"""Writes down once, before the first test, which test frames and which failures are used.

    python -m scripts.decide_test             only shows what is there
    python -m scripts.decide_test --write     adds the decision to results/test_plan.json

It only counts files and never looks at a result. The rules are in results/test_plan.json. The study reads the decision
from there, so frames that arrive later change nothing. results/before_test.json then holds the checksums of the plan,
the prediction, the settings, the weights and the code of the test, as they were before the first test.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

from fusion3d import kitti
from fusion3d.config import COMPACT, RESULTS, WEIGHTS
from fusion3d.dataset import available
from fusion3d.study import CONDITIONS, LATE, NEEDS_ALL, thirds
from fusion3d.train import KINDS, checksum, done, study_plan

FILE = RESULTS / "test_plan.json"
WRITTEN_BEFORE = ("test_plan", "prediction", "settings", "split", "image_network")  # in results/
CODE = Path(kitti.__file__).parent


def decide() -> dict:
    """The complete thirds, and the failures that cannot be tested without the missing files."""
    parts = thirds()
    here = {name: len(available(frames)) for name, frames in parts.items()}
    complete = [name for name in parts if here[name] == len(parts[name])]
    folder = COMPACT / "images_before"
    late = all((folder / f"{f:06d}_{steps:02d}.jpg").exists() for f in kitti.study_frames() for steps in (1, 3))
    left_out = [] if late else list(LATE)
    if len(complete) < 3:
        left_out += [c for c in CONDITIONS if c.startswith(NEEDS_ALL)]
    return {"thirds": complete, "frames_there": here, "late_pictures": late, "left_out": left_out}


def text_checksum(path: Path) -> str:
    """SHA-256 of a text file. Git may store other line ends, they do not count."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def seal() -> dict:
    """The checksums of everything that a test result depends on."""
    return {
        "time": time.strftime("%Y-%m-%d %H:%M"),
        "note": "written before the first test; line ends of text files do not count",
        "results": {
            n: text_checksum(RESULTS / f"{n}.json") for n in WRITTEN_BEFORE if (RESULTS / f"{n}.json").exists()
        },
        "weights": {p.stem: checksum(p) for p in sorted(WEIGHTS.glob("*.pt"))},
        "code": {p.name: text_checksum(p) for p in sorted(CODE.glob("*.py"))},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--incomplete", action="store_true", help="the waiting time is over, go on without the rest")
    args = parser.parse_args()
    plan, found = json.loads(FILE.read_text()), decide()
    steps = study_plan()
    ready = all(done(f"{kind}_1") >= steps[f"{kind}_1"].steps for kind in KINDS)
    print(json.dumps(found | {"repeat_1_is_trained": ready}, indent=1))
    if not args.write:
        return
    if "decision" in plan or (RESULTS / "test_log.json").exists():
        raise SystemExit("the decision was already made, or the test has begun")
    if not ready or "A" not in found["thirds"]:
        raise SystemExit("too early: the first repeat must be trained and third A must be there")
    if found["left_out"] and not args.incomplete:
        raise SystemExit("something is missing: wait at most three hours for it, then use --incomplete")
    plan["decision"] = {"time": time.strftime("%Y-%m-%d %H:%M"), **found}
    FILE.write_text(json.dumps(plan, indent=1) + "\n")
    (RESULTS / "before_test.json").write_text(json.dumps(seal(), indent=1) + "\n")


if __name__ == "__main__":
    main()
