"""Trains the detectors on the processor or on a graphics card, in as many sessions as necessary.

    python -m fusion3d.train --all                  the complete plan of the study, see study_plan()
    python -m fusion3d.train --all --minutes 55     stops after this time (exit code 98); the same command continues
    python -m fusion3d.train --all --device cuda    the network runs on a graphics card, the loss on the processor
    python -m fusion3d.train --memorise 12          a test of the code: can the network learn 12 frames by heart?

Everything random depends only on the seed and the number of the step. So a training that was
interrupted equals one without a break, and the three detectors of one repeat see the same frames
with the same changes in the same order. Only what the camera says is different. One exception: the
first network of a repeat also learns from the frames that arrive while it is trained. A training may change
between processor and graphics card; the log and the checkpoint say how many steps were made on which.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import kitti
from .config import CLASSES, GRID, RUNS, SCORES, WEIGHTS
from .dataset import ObjectLibrary, Painter, Variation, available, batch, no_camera, training_example
from .detections import detect
from .kitti_eval import count
from .losses import total_loss
from .model import Detector, Size
from .targets import Targets

KINDS = ("lidar", "fusion", "robust")  # what the camera columns contain during training
NOT_FINISHED = 98  # exit code
WATCHED = 120  # development frames that are looked at during a training


@dataclass(frozen=True)
class Plan:
    """Settings of one training; stored with the weights."""

    kind: str
    samples: int  # windows shown to the network, counted with repetition
    seed: int
    start: str | None = None  # run whose weights and frames this one continues with
    rate: float = 0.003  # highest learning rate
    batch: int = 4
    decay: float = 0.01

    @property
    def steps(self) -> int:
        return self.samples // self.batch


def study_plan(repeats: int = 2) -> dict[str, Plan]:
    """Complete, independent repeats of the experiment, because one training alone says little: the
    same detector trained with another seed does not reach the same numbers.

    In every repeat a LiDAR-only network is trained first. Then three detectors continue from its
    weights with the same effort: LiDAR only, with camera, and with a camera that sometimes fails.
    Their highest learning rate is only half as large, so that they do not forget what they start with.
    The second repeat begins when the first one is complete.
    """
    plans = {}
    for r in range(1, repeats + 1):
        plans[f"base_{r}"] = Plan("lidar", 40000, seed=r)
        plans |= {f"{kind}_{r}": Plan(kind, 12000, 100 + r, start=f"base_{r}", rate=0.0015) for kind in KINDS}
    return plans


def learning_rate(step: int, plan: Plan) -> float:
    """Rises during the first 30 % of the steps and then falls to almost zero (one cycle)."""
    rise = 0.3 * plan.steps
    if step < rise:
        return plan.rate * (0.1 + 0.9 * (1 - math.cos(math.pi * step / rise)) / 2)
    done = min(1.0, (step - rise) / (plan.steps - rise))
    return plan.rate * (0.001 + 0.999 * (1 + math.cos(math.pi * done)) / 2)


def painter_for(kind: str, rng: np.random.Generator) -> Painter:
    """Who fills the camera columns of one training frame."""
    if kind == "lidar":
        return no_camera
    from .camera import clean_painter, failing_painter

    return clean_painter() if kind == "fusion" else failing_painter(rng)


def load_model(path: Path) -> Detector:
    """The network of a checkpoint or of a file in weights/."""
    stored = torch.load(path, weights_only=True)
    model = Detector(Size(**stored["size"]))
    model.load_state_dict(stored["model"])
    return model.eval()


def measure(model: Detector, frames: list[int], kind: str) -> dict[str, list[float]]:
    """AP (moderate) in 3D and from above on development frames, the numbers that are watched during training."""
    painter = painter_for("lidar" if kind == "lidar" else "fusion", np.random.default_rng(0))
    found = detect(model, frames, painter).with_labels()
    return {
        name: [round(count(found, name, 1, metric).average_precision(), 2) for metric in ("3d", "bev")]
        for name in CLASSES
    }


def checksum(*paths: Path) -> str:
    """SHA-256 of the contents of the files."""
    total = hashlib.sha256()
    for path in paths:
        total.update(path.read_bytes())
    return total.hexdigest()


def code_checksum() -> str:
    """Changes when one of the files changes that decide what is learned."""
    names = ("config", "kitti", "geometry", "convert", "targets", "dataset", "camera", "model", "losses", "train")
    return checksum(*(Path(__file__).with_name(f"{n}.py") for n in names))


class Training:
    """One network, its optimizer and the files in runs/<name>/: last.pt and log.jsonl."""

    def __init__(self, name: str, plan: Plan, memorise: int | None = None, device: str = "cpu") -> None:
        self.name, self.plan, self.step, self.folder, self.device = name, plan, 0, RUNS / name, device
        self.steps_on: dict[str, int] = {}  # device -> number of steps
        self.written: int | None = None  # time stamp of the checkpoint that this program read or wrote last
        self.folder.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(plan.seed)
        self.model = Detector().to(device)
        groups = [
            {"params": [p for p in self.model.parameters() if p.ndim > 1], "weight_decay": plan.decay},
            {"params": [p for p in self.model.parameters() if p.ndim <= 1], "weight_decay": 0.0},
        ]
        self.optimizer = torch.optim.AdamW(groups, plan.rate, betas=(0.9, 0.99))
        self.frames, self.origin, self.code = available(kitti.splits()["fit"]), None, code_checksum()
        if plan.start:  # the three detectors of a repeat use the same frames, even if more have arrived since
            self.origin = checksum(RUNS / plan.start / "last.pt")
            first = torch.load(RUNS / plan.start / "last.pt", weights_only=True)
            self.model.load_state_dict(first["model"])
            self.frames = first["frames"]
        self.image_network = None if plan.kind == "lidar" else network_of_scores()
        if (self.folder / "last.pt").exists():
            stored = torch.load(self.folder / "last.pt", weights_only=True)
            if stored["plan"] != asdict(plan):
                raise SystemExit(f"{name} was started with other settings: {stored['plan']}")
            if stored.get("origin") != self.origin:
                raise SystemExit(f"{name} was started from other weights than those that {plan.start} has now")
            if stored.get("image_network") != self.image_network:
                raise SystemExit(f"{name} was started with the scores of another image network")
            self.model.load_state_dict(stored["model"])
            self.optimizer.load_state_dict(stored["optimizer"])
            self.step = stored["step"]
            self.steps_on = stored.get("steps_on", {"cpu": self.step})
            self.written = (self.folder / "last.pt").stat().st_mtime_ns
        self.variation, here = Variation(), available(kitti.splits()["dev"])
        self.development = ([f for f in here if has_scores(f)] or here)[:WATCHED]
        if memorise:
            self.frames = self.development = self.frames[:memorise]
            self.variation = Variation((0, 0, 0), 0, 0, 0, GRID[0])

    @property
    def finished(self) -> bool:
        return self.step >= self.plan.steps

    def log(self, **entry: object) -> None:
        entry = {"step": self.step, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}
        with (self.folder / "log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        print(self.name, entry, flush=True)

    def store(self) -> None:
        """Writes a new file first, so that a crash never leaves a broken checkpoint."""
        content = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(), "step": self.step}
        content = on_processor(content) | {"steps_on": self.steps_on}
        content |= {"plan": asdict(self.plan), "size": asdict(self.model.size), "frames": self.frames}
        content |= {"origin": self.origin, "code": self.code, "image_network": self.image_network}
        draft, file = self.folder / "last.tmp", self.folder / "last.pt"
        if (file.stat().st_mtime_ns if file.exists() else None) != self.written:
            raise SystemExit(f"another program has written {file} in the meantime, this one stops")
        torch.save(content, draft)
        self.written = draft.stat().st_mtime_ns
        for wait in (1, 5, 20, None):  # Windows refuses this while another program reads the old file
            try:
                draft.replace(file)
                return
            except PermissionError:
                if wait is None:
                    raise
                time.sleep(wait)

    def prepare(self, step: int) -> tuple[list[int], tuple, list[Targets]]:
        """The frames of a step, what the network gets and what it should answer."""
        rng, few = np.random.default_rng((self.plan.seed, step)), len(self.frames) < self.plan.batch
        chosen = [self.frames[i] for i in rng.choice(len(self.frames), self.plan.batch, replace=few)]
        examples = []
        for i, frame in enumerate(chosen):
            painter = painter_for(self.plan.kind, np.random.default_rng((self.plan.seed, step, i, 1)))
            examples.append(training_example(frame, self.library, painter, self.variation, rng))
        return chosen, batch(examples), [e.targets for e in examples]

    def learn(self, chosen: list[int], inputs: tuple, targets: list[Targets]) -> dict[str, float]:
        """One step; returns the parts of the loss."""
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate(self.step, self.plan)
        points, group, place, *shape = inputs
        heat, box = self.model(points.to(self.device), group.to(self.device), place.to(self.device), *shape)
        loss, parts = total_loss(heat.cpu(), box.cpu(), targets)
        self.optimizer.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
        if not math.isfinite(loss.item()) or not math.isfinite(norm.item()):
            raise FloatingPointError(f"loss {loss.item()} in step {self.step}, frames {chosen}")
        self.optimizer.step()
        self.step += 1
        self.steps_on[self.device] = self.steps_on.get(self.device, 0) + 1
        return {**parts, "norm": norm.item()}

    def run(self, minutes: float = math.inf, every: int = 2000) -> bool:
        """Learns until the plan is finished (True) or the time is over (False)."""
        begin = saved = clock = time.time()
        self.library = ObjectLibrary(self.frames)
        objects = {n: len(self.library.box[n]) for n in CLASSES}
        self.log(
            frames=len(self.frames),
            objects=objects,
            development=len(self.development),
            steps=self.plan.steps,
            code=self.code[:12],
            device=self.device,
            torch=torch.__version__,
        )
        self.model.train()
        sums: dict[str, float] = {}
        seen = 0
        with ThreadPoolExecutor(1) as helper:  # prepares the next frames while the network computes
            following = helper.submit(self.prepare, self.step)
            while not self.finished and time.time() - begin < 60 * minutes:
                ready = following.result()
                following = helper.submit(self.prepare, self.step + 1)
                for key, value in self.learn(*ready).items():
                    sums[key] = sums.get(key, 0.0) + value
                seen += 1
                if self.step % 100 == 0 or self.finished:
                    seconds = round((time.time() - clock) / seen / self.plan.batch, 3)
                    self.log(**{k: round(v / seen, 4) for k, v in sums.items()}, seconds_per_sample=seconds)
                    sums, seen, clock = {}, 0, time.time()
                if time.time() - saved > 180:
                    self.store()
                    saved = time.time()
                if self.step % every == 0 and not self.finished:
                    self.log(dev=self.measure())
                    clock = time.time()
        self.store()
        if self.finished:
            self.log(dev=self.measure(), finished=True, steps_on=self.steps_on)
        return self.finished

    def measure(self) -> dict[str, list[float]]:
        """The numbers that are watched, always computed on the processor."""
        result = measure(self.model.cpu(), self.development, self.plan.kind)
        self.model.to(self.device).train()
        return result


def on_processor(content: object) -> object:
    """The same content with all tensors in the memory of the processor, so that every computer can load it."""
    if isinstance(content, dict):
        return {k: on_processor(v) for k, v in content.items()}
    if isinstance(content, (list, tuple)):
        return type(content)(on_processor(v) for v in content)
    return content.cpu() if isinstance(content, torch.Tensor) else content


def has_scores(frame: int) -> bool:
    """Is the answer of the image network for this frame on the disk?"""
    return (SCORES / "clean" / f"{frame:06d}.npy").exists()


def network_of_scores() -> str:
    """Checksum of the image network that made the stored scores, see store_scores.py."""
    note = SCORES / "clean" / "network.txt"
    return note.read_text() if note.exists() else "unknown"


def complete_scores(training: Training, threads: int) -> None:
    """A detector with a camera may only start if the stored scores come from the published image network. Scores
    of frames that arrived later are added."""
    if training.image_network != checksum(WEIGHTS / "image_network.pt"):
        print(f"{training.name} waits: first run fusion3d.store_scores with the final image network", flush=True)
        sys.exit(NOT_FINISHED)
    if not all(map(has_scores, training.frames)):
        print("some frames have no image scores yet, they are computed first", flush=True)
        command = [sys.executable, "-m", "fusion3d.store_scores", "--splits", "fit", "dev", "--threads", str(threads)]
        subprocess.run(command, check=True)  # its memory is free again afterwards


def done(name: str) -> int:
    """Steps that a training has behind it."""
    path = RUNS / name / "last.pt"
    return torch.load(path, weights_only=True)["step"] if path.exists() else 0


def next_run(plans: dict[str, Plan]) -> str | None:
    """The first training of the plan that is not finished."""
    return next((name for name, plan in plans.items() if done(name) < plan.steps), None)


def warn_about_changed_code(training: Training) -> None:
    """The detectors of one repeat are only comparable if they learned with the same code."""
    for kind in KINDS:
        path = RUNS / f"{kind}_{training.name[-1]}" / "last.pt"
        if training.plan.start and path.exists():
            other = torch.load(path, weights_only=True).get("code")
            if other != training.code:
                print(f"WARNING: {path.parent.name} learned with other code than {training.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--all", action="store_true", help="all trainings of the study, one after the other")
    what.add_argument("--memorise", type=int, metavar="FRAMES", help="learn a few frames by heart")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--only", nargs="+", help="with --all: only these trainings, so that two devices can share them"
    )
    parser.add_argument("--minutes", type=float, default=math.inf)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.memorise:
        Training(f"memorise_{args.memorise}", Plan("lidar", 1400, 1, rate=0.004), args.memorise, args.device).run()
        return
    begin, everything = time.time(), study_plan(args.repeats)
    plans = {name: plan for name, plan in everything.items() if not args.only or name in args.only}
    while name := next_run(plans):
        first = plans[name].start
        if first and done(first) < everything[first].steps:
            print(f"{name} waits until {first} is finished", flush=True)
            sys.exit(NOT_FINISHED)
        training = Training(name, plans[name], device=args.device)
        warn_about_changed_code(training)
        if plans[name].kind != "lidar":
            complete_scores(training, args.threads)
        if not training.run(args.minutes - (time.time() - begin) / 60):
            print("time is over, the same command continues", flush=True)
            sys.exit(NOT_FINISHED)


if __name__ == "__main__":
    main()
