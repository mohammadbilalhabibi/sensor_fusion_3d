"""Measures how long one frame takes and whether the fast networks still give the same answers.

    python -m scripts.speed --part same     detections with OpenVINO against PyTorch, on development frames
    python -m scripts.speed --part time     milliseconds per frame, one frame after the other as in a car
    python -m scripts.speed --part check    milliseconds per frame of the check that finds a turned camera (watch.py)

All parts write into results/speed.json; the first two need OpenVINO (pip install openvino). Nothing else should run
during the last two; the load of the other programs is stored with the result. In the second part a time is counted
from the picture, the points and the calibration in memory to the list of boxes. The points are already cut to what the
camera sees. In the third part it also contains reading the picture and the points from the disk.
"""

import argparse
import importlib.util
import json
import os
import platform
import time

import cv2
import numpy as np
import psutil
import torch

from fusion3d import kitti
from fusion3d.camera import INPUT, CameraPainter, _calibration, image_network, network_image
from fusion3d.config import RESULTS, WEIGHTS
from fusion3d.dataset import available, batch, load_scene, network_inputs
from fusion3d.detections import detect, detect_all
from fusion3d.faults import PICTURES
from fusion3d.geometry import wrap
from fusion3d.runtime import FastDetector, runner
from fusion3d.targets import decode
from fusion3d.train import load_model
from fusion3d.watch import PICTURES as TOGETHER
from fusion3d.watch import fit_curve, remaining

FILE = RESULTS / "speed.json"
STAGES = ("image network", "paint points", "sort into cells", "detector", "boxes")


def write(key: str, value: dict) -> None:
    content = json.loads(FILE.read_text()) if FILE.exists() else {}
    FILE.write_text(json.dumps(content | {key: value}, indent=1) + "\n")


def same(weights: str, frames: list[int]) -> dict:
    """Do both ways of running the network find the same objects? The fast one runs as in the
    test, three frames at the same time."""
    model = load_model(WEIGHTS / f"{weights}.pt")
    slow = detect(model, frames, CameraPainter())
    fast = detect_all(FastDetector(model), frames, [CameraPainter()], workers=3)[0]
    result = {"frames": len(frames), "objects_pytorch": 0, "objects_openvino": 0, "same_objects": 0}
    worst_box = worst_turn = worst_score = 0.0
    for i in range(len(frames)):
        a, b = slow.boxes[i], fast.boxes[i]
        result["objects_pytorch"] += len(a)
        result["objects_openvino"] += len(b)
        for j in range(len(a)):
            near = np.flatnonzero(
                (fast.kinds[i] == slow.kinds[i][j]) & (np.abs(b[:, :3] - a[j, :3]).max(axis=1) < 0.01)
            )
            if len(near):
                k = near[np.abs(fast.scores[i][near] - slow.scores[i][j]).argmin()]
                result["same_objects"] += 1
                worst_box = max(worst_box, float(np.abs(b[k, :6] - a[j, :6]).max()))
                worst_turn = max(worst_turn, float(abs(wrap(b[k, 6] - a[j, 6]))))
                worst_score = max(worst_score, float(abs(fast.scores[i][k] - slow.scores[i][j])))
    return result | {
        "largest_difference_box_m": round(worst_box, 6),
        "largest_difference_yaw_rad": round(worst_turn, 6),
        "largest_difference_score": round(worst_score, 6),
    }


def one_device(weights: str, frames: list[int], warm_up: int) -> dict:
    see, detector = runner(image_network(), (1, 3, *INPUT)), FastDetector(load_model(WEIGHTS / f"{weights}.pt"))
    painter, times = CameraPainter(), []
    for frame in frames:
        picture, scene = PICTURES["clean"](frame), load_scene(frame)
        _calibration(frame)  # reads the file now, so that the time below is without it
        marks = [time.perf_counter()]
        scores = see(network_image(picture))[0][0]
        marks.append(time.perf_counter())
        paint = painter(frame, scene.points, scores)
        marks.append(time.perf_counter())
        inputs = batch([network_inputs(scene.points, paint)])
        marks.append(time.perf_counter())
        heat, box = detector(*inputs)
        marks.append(time.perf_counter())
        decode(heat[0].numpy(), box[0].numpy())
        marks.append(time.perf_counter())
        times.append(np.diff(marks) * 1000)
    kept = np.array(times[warm_up:])
    whole = kept.sum(axis=1)
    return {
        "frames": len(kept),
        "median_ms": round(float(np.median(whole)), 1),
        "percentile_95_ms": round(float(np.percentile(whole, 95)), 1),
        "stages_median_ms": {s: round(float(v), 1) for s, v in zip(STAGES, np.median(kept, axis=0), strict=True)},
    }


def timing(weights: str, frames: list[int], warm_up: int) -> dict:
    import openvino

    core = openvino.Core()
    graphics = any(d.startswith("GPU") for d in core.available_devices)
    before, result = psutil.cpu_percent(5), {}
    for device in ("GPU.0", "CPU") if graphics else ("CPU",):
        os.environ["FUSION3D_DEVICE"] = device
        result[device] = {"name": core.get_property(device, "FULL_DEVICE_NAME")} | one_device(weights, frames, warm_up)
        print(device, result[device], flush=True)
    return result | {
        "load_of_other_programs_percent": [before, psutil.cpu_percent(5)],  # before and after
        "warm_up_frames": warm_up,
        "threads": torch.get_num_threads(),
        "openvino": openvino.__version__,
        "processor": platform.processor(),
        "time": time.strftime("%Y-%m-%d %H:%M"),
    }


def check_time(frames: list[int], warm_up: int) -> dict:
    """The check on one core: the curve of the new picture, added to those before it, and the best angle."""
    cv2.setNumThreads(1)
    before, curves, times = psutil.cpu_percent(5), [], []
    for frame in frames:
        start = time.perf_counter()
        curves.append(fit_curve(frame))
        remaining(np.sum(curves[-TOGETHER:], axis=0))
        times.append((time.perf_counter() - start) * 1000)
    kept = np.array(times[warm_up:])
    return {
        "frames": len(kept),
        "median_ms": round(float(np.median(kept)), 1),
        "percentile_95_ms": round(float(np.percentile(kept, 95)), 1),
        "load_of_other_programs_percent": [before, psutil.cpu_percent(5)],
        "warm_up_frames": warm_up,
        "threads": 1,
        "time": time.strftime("%Y-%m-%d %H:%M"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=("same", "time", "check"), required=True)
    parser.add_argument("--weights", default="fusion_1")
    parser.add_argument("--frames", type=int, help="default: 20 for the first part, 120 for the others")
    args = parser.parse_args()
    if args.part != "check" and importlib.util.find_spec("openvino") is None:
        raise SystemExit("this measurement is about OpenVINO: pip install openvino")
    dev = available(kitti.splits()["dev"])
    count = args.frames or (20 if args.part == "same" else 120)
    frames = [dev[i] for i in np.linspace(0, len(dev) - 1, count).astype(int)]
    warm_up = min(20, count // 3)
    if args.part == "check":
        result = check_time(frames, warm_up)
    else:
        result = same(args.weights, frames) if args.part == "same" else timing(args.weights, frames, warm_up)
        result = {"weights": args.weights} | result
    write(args.part, result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
