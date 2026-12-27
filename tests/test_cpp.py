"""The exported network and the C++ program find the same objects as the Python code.

The second test needs the finished program: cmake -S cpp -B cpp/build, then cmake --build cpp/build --config Release"""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from fusion3d import export
from fusion3d.camera import CameraPainter, Mounting
from fusion3d.config import CLASSES, SCORES
from fusion3d.dataset import batch, load_scene, network_inputs
from fusion3d.detections import detect
from fusion3d.model import Detector, Size

onnxruntime = pytest.importorskip("onnxruntime")
BUILD = Path(__file__).resolve().parent.parent / "cpp" / "build"
PLACES = (BUILD / "detect", BUILD / "detect.exe", BUILD / "Release" / "detect.exe")
PROGRAM = os.environ.get("FUSION3D_CPP") or next((str(p) for p in PLACES if p.exists()), None)


def library() -> str:
    folder = Path(onnxruntime.__file__).parent / "capi"
    return str(next(p for pattern in ("onnxruntime.dll", "libonnxruntime.*") for p in sorted(folder.glob(pattern))))


@pytest.fixture(scope="module")
def network(world: list[int], tmp_path_factory: pytest.TempPathFactory) -> tuple[Detector, Path]:
    """A network that answers with many objects although it was never trained, and its ONNX file."""
    torch.manual_seed(0)
    model = Detector(Size(8, 16, 16, 16)).eval()
    with torch.no_grad():
        model.points.first[0].weight.normal_(0, 0.3)  # the camera columns count from the start
        model.heat.bias.fill_(-1.0)
        model.heat.weight.mul_(5)
    (SCORES / "clean").mkdir(parents=True, exist_ok=True)
    np.save(SCORES / "clean" / f"{world[0]:06d}.npy", np.random.default_rng(1).integers(0, 255, (5, 72, 232), np.uint8))
    path = tmp_path_factory.mktemp("onnx") / "network.onnx"
    export.export(model, path)
    return model, path


def test_exported_network_gives_the_same_answers(world: list[int], network: tuple[Detector, Path]) -> None:
    model, path = network
    scene = load_scene(world[0])
    inputs = batch([network_inputs(scene.points, scene.paint)])[:3]
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    answers = session.run(None, {n: x.numpy() for n, x in zip(("points", "group", "place"), inputs, strict=True)})
    with torch.inference_mode():
        for own, other in zip(model(*inputs, 1), answers, strict=True):
            assert np.allclose(own.numpy(), other, atol=1e-3)


@pytest.mark.skipif(PROGRAM is None, reason="the C++ program is not built")
@pytest.mark.parametrize("yaw", [0.0, -2.0])
def test_cpp_program_finds_the_same_objects(
    world: list[int], network: tuple[Detector, Path], tmp_path: Path, yaw: float
) -> None:
    model, path = network
    export.write_frame(world[0], tmp_path / "one.frame")
    command = [PROGRAM, library(), str(path), str(tmp_path / "one.frame"), "--yaw", str(yaw)]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    lines = [line.split() for line in output.splitlines()]
    own = detect(model, [world[0]], CameraPainter(mounting=Mounting(yaw=yaw)))
    assert len(lines) == len(own.scores[0]) > 5
    theirs = np.array([[CLASSES.index(name), *map(float, values)] for name, *values in lines])
    ours = np.column_stack([own.kinds[0], own.boxes[0], own.scores[0]])
    near = np.abs(theirs[:, None] - ours[None]).max(axis=2) < 2e-3  # objects with equal scores may change places
    assert near.any(axis=0).all() and near.any(axis=1).all()
    assert (np.diff(theirs[:, -1]) <= 0).all()  # best first
