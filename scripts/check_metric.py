"""Compares this project's metric with KITTI's own C++ program on the same boxes.

    python scripts/check_metric.py [--detections file.npz] [--frames 1500]

It compiles `evaluate_object.cpp` from the KITTI development kit (loaded by fusion3d.download)
and lets both programs evaluate the same detections. Without --detections it makes some up: labelled
boxes with random errors, missing boxes and false alarms. Needs the Visual Studio 2019
build tools or g++ (tested on Windows only).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fusion3d import kitti  # noqa: E402
from fusion3d.config import CLASSES, RAW, RESULTS  # noqa: E402
from fusion3d.kitti_eval import LEVELS, evaluate, prepare  # noqa: E402

HERE = Path(__file__).resolve().parent
HEADERS = (
    "strings.h",
    "dirent.h",
    "boost/numeric/ublas/matrix.hpp",
    "boost/numeric/ublas/io.hpp",
    "boost/geometry.hpp",
    "boost/geometry/geometries/point_xy.hpp",
    "boost/geometry/geometries/polygon.hpp",
    "boost/geometry/geometries/adapted/c_array.hpp",
)
VCVARS = r"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat"


def build(folder: Path, frames: int) -> Path:
    """Compiles the official program for this number of frames; the evaluation itself is not changed."""
    code = (RAW / "devkit" / "cpp" / "evaluate_object.cpp").read_text(encoding="utf-8")
    code = code.replace("const int32_t N_TESTIMAGES = 7518;", f"const int32_t N_TESTIMAGES = {frames};")
    code = code.replace("  system(", "  (void)(")  # no plots and no shell commands
    (folder / "evaluate.cpp").write_text(code, encoding="utf-8")
    shutil.copy(RAW / "devkit" / "cpp" / "mail.h", folder)
    shutil.copy(HERE / "official_metric" / "shim.hpp", folder)
    for name in HEADERS if os.name == "nt" else HEADERS[2:]:  # Linux has its own strings.h and dirent.h
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text('#include "shim.hpp"\n')
    if shutil.which("g++"):
        command = ["g++", "-O2", "-std=c++14", "-w", "-I.", "-o", "evaluate", "evaluate.cpp"]
        subprocess.run(command, cwd=folder, check=True)
        return folder / "evaluate"
    subprocess.run(
        f'"{VCVARS}" >nul && cl /nologo /O2 /EHsc /std:c++14 /w /D_USE_MATH_DEFINES /D_CRT_SECURE_NO_WARNINGS '
        "/I. evaluate.cpp /Fe:evaluate.exe >build.log",
        cwd=folder,
        check=True,
        shell=True,
    )
    return folder / "evaluate.exe"


def official(truth: list[kitti.Objects], found: list[kitti.Objects]) -> dict:
    """AP of the official program: result[metric][class][level]."""
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        for name in ("data/object/label_2", "results/run/data", "results/run/plot"):
            (folder / name).mkdir(parents=True)
        for i, (t, f) in enumerate(zip(truth, found, strict=True)):
            lines = [" ".join(line.split()[:15]) for line in t.format().splitlines()]
            (folder / f"data/object/label_2/{i:06d}.txt").write_text("\n".join(lines) + "\n")
            (folder / f"results/run/data/{i:06d}.txt").write_text(f.format())
        program = build(folder, len(truth))
        subprocess.run([str(program), "run"], cwd=folder, check=True, stdout=subprocess.DEVNULL)
        result: dict = {}
        for metric, suffix in (("bev", "_ground"), ("3d", "_3d")):
            for name in CLASSES:
                rows = (folder / f"results/run/stats_{name.lower()}_detection{suffix}.txt").read_text().splitlines()
                values = [100 * sum(float(x) for x in row.split()[1:41]) / 40 for row in rows]
                result.setdefault(metric, {})[name] = dict(zip(LEVELS, values, strict=True))
        return result


def made_up(truth: list[kitti.Objects], frames: list[int], seed: int = 0) -> list[kitti.Objects]:
    """Imperfect detections: labels with errors, some missing, some of the wrong class, some invented."""
    rng, out = np.random.default_rng(seed), []
    for t, frame in zip(truth, frames, strict=True):
        calib = kitti.calibration(frame)
        real = t[t.name != "DontCare"]
        boxes = kitti.boxes_to_lidar(real, calib)
        boxes[:, :2] += rng.normal(0, 0.15, (len(boxes), 2))
        boxes[:, 2] += rng.normal(0, 0.08, len(boxes))
        boxes[:, 3:6] *= np.exp(rng.normal(0, 0.05, (len(boxes), 3)))
        boxes[:, 6] += rng.normal(0, 0.05, len(boxes))
        names = np.where(rng.random(len(real)) < 0.1, rng.choice(CLASSES, len(real)), real.name)
        keep = np.isin(names, [*CLASSES, "Van"]) & (rng.random(len(real)) < 0.85)
        names = np.where(names == "Van", "Car", names)
        n = rng.poisson(1.5)
        extra = np.column_stack(
            [
                rng.uniform(5, 50, n),
                rng.uniform(-20, 20, n),
                rng.uniform(-1.5, -0.5, n),
                rng.uniform(0.8, 4, n),
                rng.uniform(0.6, 1.8, n),
                rng.uniform(1.4, 1.9, n),
                rng.uniform(-3, 3, n),
            ]
        )
        twice = keep & (rng.random(len(real)) < 0.1)  # the same object found two times
        boxes = np.concatenate([boxes[keep], boxes[twice] + 0.05, extra])
        names = np.concatenate([names[keep], names[twice], rng.choice(CLASSES, n)])
        scores = np.concatenate([rng.beta(4, 2, keep.sum()), rng.beta(3, 3, twice.sum()), rng.beta(2, 4, n)])
        out.append(kitti.boxes_to_objects(boxes, names, scores, calib, (1242, 375)))
    return [kitti.Objects.parse(o.format()) for o in out]  # rounded in the same way for both programs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detections", type=Path, help="stored detections of this project (default: made-up boxes)")
    parser.add_argument("--frames", type=int, default=1500)
    args = parser.parse_args()
    os.environ.setdefault("TMP", str(RAW.parent))
    if args.detections:
        from fusion3d.detections import load

        frames, found = load(args.detections)
        found = [kitti.Objects.parse(o.format()) for o in found]
    else:
        frames = kitti.splits()["fit"][: args.frames]
        found = None
    truth = [kitti.labels(f) for f in frames]
    found = found or made_up(truth, frames)
    truth = [kitti.Objects.parse(t.format()) for t in truth]
    theirs, ours = official(truth, found), evaluate(prepare(truth, found), ("bev", "3d"))
    worst = 0.0
    for metric in theirs:
        for name in CLASSES:
            row = [(theirs[metric][name][w], ours[metric][name][w]) for w in LEVELS]
            worst = max(worst, *(abs(a - b) for a, b in row))
            print(f"{metric:4s}{name:11s}" + "   ".join(f"official {a:7.3f}  own {b:7.3f}" for a, b in row))
    print(f"largest difference: {worst:.4f} points on {len(frames)} frames")
    if args.detections:
        report = {
            "detections": f"{args.detections.parent.name}/{args.detections.stem}",
            "frames": len(frames),
            "largest_difference": worst,
            "official": theirs,
            "own": ours,
        }
        (RESULTS / "metric_check.json").write_text(json.dumps(report, indent=1) + "\n")
    if worst > 0.01:
        sys.exit("the two programs do not agree")


if __name__ == "__main__":
    main()
