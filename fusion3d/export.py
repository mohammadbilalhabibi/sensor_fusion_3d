"""Writes the detector as an ONNX file, and single frames for the C++ program in cpp/.

python -m fusion3d.export --model fusion_1                      data/onnx/fusion_1.onnx
python -m fusion3d.export --model fusion_1 --frame 4768         also data/onnx/004768.frame
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import kitti
from .camera import stored_scores
from .config import DATA, WEIGHTS
from .convert import read_points
from .dataset import batch, in_grid, network_inputs, no_camera
from .detections import image_size
from .model import Detector
from .train import load_model

ONNX = DATA / "onnx"


class OneFrame(nn.Module):
    """The detector for a single frame, with nothing but arrays as inputs."""

    def __init__(self, model: Detector) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, points: torch.Tensor, group: torch.Tensor, place: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(points, group, place, 1)


def export(model: Detector, path: Path) -> None:
    """points (n, 12), group (n,), place (cells,) -> heat (1, 3, 128, 128), box (1, 11, 128, 128)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.random.default_rng(0).uniform([0, -20, -2, 0, 0], [50, 20, 1, 1, 63], (500, 5)).astype(np.float32)
    inputs = batch([network_inputs(points, no_camera(0, points))])[:3]
    with torch.inference_mode():
        torch.onnx.export(
            OneFrame(model).eval().requires_grad_(False),
            inputs,
            str(path),
            input_names=["points", "group", "place"],
            output_names=["heat", "box"],
            dynamic_axes={"points": {0: "n"}, "group": {0: "n"}, "place": {0: "cells"}},
            opset_version=18,
            dynamo=False,
        )


def write_frame(frame: int, path: Path) -> None:
    """All sensor data of one frame in one simple binary file, little endian:

    int32 x 6: points, kinds, rows and columns of the score map, width and height of the image
    float32: 3 x 4 matrix from the LiDAR to the camera, 3 x 4 matrix from the camera to the image,
             points (n, 4) with x y z reflectivity, scores (kinds, rows, columns)
    """
    points, calib, scores = read_points(frame), kitti.calibration(frame), stored_scores(frame)
    points = points[in_grid(points)][:, :4]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.array([len(points), *scores.shape, *image_size(frame)], dtype="<i4").tofile(f)
        for part in (calib.lidar_to_camera[:3], calib.projection, points, scores):
            part.astype("<f4").tofile(f)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="fusion_1")
    parser.add_argument("--frame", type=int, nargs="*", default=[])
    args = parser.parse_args()
    export(load_model(WEIGHTS / f"{args.model}.pt"), ONNX / f"{args.model}.onnx")
    print(ONNX / f"{args.model}.onnx")
    for frame in args.frame:
        write_frame(frame, ONNX / f"{frame:06d}.frame")
        print(ONNX / f"{frame:06d}.frame")


if __name__ == "__main__":
    main()
