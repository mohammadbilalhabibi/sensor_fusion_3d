"""Runs a finished network fast: on the integrated graphics unit with OpenVINO if that is installed,
otherwise with PyTorch on the processor. The answers are the same: scripts/speed.py compares them and
writes the differences into results/speed.json.

The environment variable FUSION3D_DEVICE (for example CPU) chooses another OpenVINO device."""

import copy
import os
import threading
from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.utils.fusion import fuse_linear_bn_eval

from .config import GRID
from .model import Detector

Runner = Callable[[np.ndarray], tuple[np.ndarray, ...]]


def runner(module: nn.Module, shape: tuple[int, ...], precision: str = "f32") -> Runner:
    """The module as a function: one array of the given shape in, a tuple of arrays out.
    Several threads may call it at the same time."""
    module = module.eval().requires_grad_(False)
    try:
        import openvino
    except ImportError:

        def run(value: np.ndarray) -> tuple[np.ndarray, ...]:
            with torch.inference_mode():
                answer = module(torch.from_numpy(value))
            return tuple(a.numpy() for a in (answer if isinstance(answer, tuple) else (answer,)))

        return run
    core = openvino.Core()
    device = os.environ.get("FUSION3D_DEVICE") or (
        "GPU.0" if any(d.startswith("GPU") for d in core.available_devices) else "CPU"
    )
    # two requests at the same time, but never waiting for more of them to form a batch (that costs up to a second)
    options = {"INFERENCE_PRECISION_HINT": precision, "NUM_STREAMS": "2"}
    if device == "CPU":
        options = {"INFERENCE_PRECISION_HINT": precision, "INFERENCE_NUM_THREADS": torch.get_num_threads()}
    model = openvino.convert_model(module, example_input=torch.zeros(shape), input=list(shape))
    compiled = core.compile_model(model, device, options)
    own = threading.local()

    def run_fast(value: np.ndarray) -> tuple[np.ndarray, ...]:
        if not hasattr(own, "request"):
            own.request = compiled.create_infer_request()
        return tuple(np.array(a) for a in own.request.infer([value]).values())

    return run_fast


class FastDetector:
    """A detector whose large part, the bird's-eye-view network, runs through runner()."""

    class See(nn.Module):
        def __init__(self, model: Detector) -> None:
            super().__init__()
            self.model = model

        def forward(self, grid: Tensor) -> tuple[Tensor, Tensor]:
            return self.model.see(grid)

    def __init__(self, model: Detector, precision: str = "f32") -> None:
        self.points = copy.deepcopy(model.eval().points)
        for layers in (self.points.first, self.points.second, self.points.mix):
            layers[0], layers[1] = fuse_linear_bn_eval(layers[0], layers[1]), nn.Identity()  # one step instead of two
        self.see = runner(self.See(model), (1, model.size.cell, *GRID), precision)

    @torch.inference_mode()
    def __call__(self, points: Tensor, group: Tensor, place: Tensor, *_) -> tuple[Tensor, Tensor]:
        features = self.points(points, group, len(place)).numpy()
        grid = np.zeros((1, features.shape[1], GRID[0] * GRID[1]), dtype=np.float32)
        grid[0][:, place.numpy()] = features.T  # the same as model.grid(), but directly in the order of the network
        heat, box = self.see(grid.reshape(1, -1, *GRID))
        return torch.from_numpy(heat), torch.from_numpy(box)
