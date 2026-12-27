"""Turns finished trainings into small weight files in weights/.

    python -m fusion3d.publish                      all finished detectors of the study
    python -m fusion3d.publish --runs fusion_1

The weights are rounded to 16 bits, which halves the file. All final measurements use these files,
so what is published is exactly what was tested. It stops if the detectors of a repeat are not comparable.
results/training.json says how many frames and steps every training had, and on which device.
"""

import argparse
import json

import torch

from .config import RESULTS, RUNS, WEIGHTS
from .train import KINDS, checksum, done, study_plan


def check_repeat(repeat: str) -> None:
    """The detectors of a repeat must have the same first weights and frames, and the published image network."""
    stored = {}
    for kind in KINDS:
        path = RUNS / f"{kind}_{repeat}" / "last.pt"
        if path.exists():
            whole = torch.load(path, weights_only=True)
            stored[path.parent.name] = {k: whole.get(k) for k in ("origin", "frames", "code", "image_network")}
    for key in ("origin", "frames"):
        if any(s[key] != next(iter(stored.values()))[key] for s in stored.values()):
            raise SystemExit(f"the detectors of repeat {repeat} do not have the same {key}: {', '.join(stored)}")
    if len({s["code"] for s in stored.values()}) > 1:
        print(f"note: the code was changed between the trainings of repeat {repeat}")
    network = checksum(WEIGHTS / "image_network.pt")
    for name, s in stored.items():
        if not name.startswith("lidar") and s["image_network"] != network:
            raise SystemExit(f"{name} learned with the scores of another image network than weights/image_network.pt")


def publish(run: str) -> None:
    stored = torch.load(RUNS / run / "last.pt", weights_only=True)
    if stored["step"] < stored["plan"]["samples"] // stored["plan"]["batch"]:
        raise SystemExit(f"the training {run} is not finished")
    small = {k: v.half() if v.is_floating_point() else v for k, v in stored["model"].items()}
    WEIGHTS.mkdir(exist_ok=True)
    path = WEIGHTS / f"{run}.pt"
    torch.save({"model": small, "size": stored["size"], "plan": stored["plan"]}, path)
    print(path, f"{path.stat().st_size / 1e6:.1f} MB")


def note(runs: list[str]) -> None:
    """Adds the facts about these trainings, and about the networks they started from, to results/training.json."""
    file = RESULTS / "training.json"
    facts = json.loads(file.read_text()) if file.exists() else {}
    for run in runs:
        stored = torch.load(RUNS / run / "last.pt", weights_only=True)
        steps = stored.get("steps_on", {"cpu": stored["step"]})
        facts[run] = {
            "steps": stored["step"],
            "frames": len(stored["frames"]),
            "steps_on": steps,
            "plan": stored["plan"],
        }
    file.write_text(json.dumps(dict(sorted(facts.items(), key=lambda f: f[0][::-1])), indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+")
    args = parser.parse_args()
    finished = [n for n, plan in study_plan(9).items() if plan.start and done(n) >= plan.steps]
    chosen = args.runs or finished
    for repeat in sorted({run[-1] for run in chosen}):
        check_repeat(repeat)
    for run in chosen:
        publish(run)
    if chosen:
        note(sorted({f"base_{run[-1]}" for run in chosen} | set(chosen)))


if __name__ == "__main__":
    main()
