"""The camera branch: a pretrained image network, its stored answers, and painting LiDAR points with them.

The image network (LRASPP with MobileNetV3 from torchvision, trained on COCO images) stays as it is.
Only its last layer is replaced by an own one, fitted in fit_readout.py: five scores per image cell
that say what a LiDAR point falling there belongs to. The network runs once per image and the
scores are stored. A point then looks up the scores of its pixel (idea of PointPainting, CVPR 2020),
so a calibration error is nothing but a look at the wrong place, and no image has to be read during
training.
"""

import functools
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor, nn

from . import kitti
from .config import SCORES, WEIGHTS
from .model import CAMERA_COLUMNS

KINDS = ("background", "car", "other vehicle", "person", "cyclist")
INPUT = (576, 1856)  # height and width of the network input, about 1.5 times the KITTI image
CELLS = (INPUT[0] // 8, INPUT[1] // 8)
QUARTERS = 4  # groups of fitting drives, see ImageNetwork
FEATURES = 168
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_SPREAD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ImageNetwork(nn.Module):
    """Image (1, 3, height, width) -> scores (1, 5, height / 8, width / 8) that add up to 1.

    The last layer is fitted on KITTI, see fit_readout.py. For the pictures it was fitted on it would be too good, and
    the detectors that learn from these pictures would trust the camera too much. So there are four more last layers,
    each fitted without one quarter of the drives, and only they look at the pictures of that quarter.
    """

    def __init__(self, pretrained: Path | None = None) -> None:
        super().__init__()
        from torchvision.models.segmentation import lraspp_mobilenet_v3_large

        network = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None)
        if pretrained:
            network.load_state_dict(torch.load(pretrained, weights_only=True))
        self.backbone, self.head = network.backbone, network.classifier
        self.readout = nn.Conv2d(FEATURES, len(KINDS), 1)
        self.held_out = nn.Conv2d(FEATURES, QUARTERS * len(KINDS), 1)

    def features(self, image: Tensor) -> Tensor:
        """What the last layer sees: 40 channels with fine detail and 128 with meaning."""
        maps = self.backbone(image)
        deep = self.head.cbr(maps["high"]) * self.head.scale(maps["high"])
        deep = nn.functional.interpolate(deep, size=maps["low"].shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([maps["low"], deep], dim=1)

    def forward(self, image: Tensor) -> Tensor:
        return self.readout(self.features(image)).softmax(dim=1)

    def all_scores(self, image: Tensor) -> Tensor:
        """(1 + QUARTERS, 5, height / 8, width / 8): the normal scores, then those of the four other layers."""
        x = self.features(image)
        rest = self.held_out(x).unflatten(1, (QUARTERS, len(KINDS)))[0]
        return torch.cat([self.readout(x), rest]).softmax(dim=1)


@functools.cache
def quarter_of_drive() -> dict[str, int]:
    """Which quarter of the fitting drives a drive belongs to; drives of the other splits are not in the list."""
    drives = sorted({kitti.drives()[f][0] for f in kitti.splits()["fit"]})
    return {drive: i % QUARTERS for i, drive in enumerate(drives)}


def network_image(image: np.ndarray) -> np.ndarray:
    """uint8 image (h, w, 3) -> float32 network input (1, 3, *INPUT)."""
    resized = cv2.resize(image, INPUT[::-1], interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    return np.ascontiguousarray(((resized - _MEAN) / _SPREAD).transpose(2, 0, 1)[None])


def look_up(scores: np.ndarray, pixel: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    """Scores (channels, h, w) at the pixels (n, 2) of an image (width, height), interpolated between
    the four nearest cells; zeros for pixels outside the image."""
    h, w = scores.shape[1:]
    inside = np.all((pixel >= 0) & (pixel <= np.array(image_size) - 1), axis=1)
    x = np.clip((pixel[inside, 0] + 0.5) / image_size[0] * w - 0.5, 0, w - 1)
    y = np.clip((pixel[inside, 1] + 0.5) / image_size[1] * h - 0.5, 0, h - 1)
    x0, y0 = np.minimum(x.astype(int), w - 2), np.minimum(y.astype(int), h - 2)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    table = np.ascontiguousarray(scores.reshape(len(scores), -1).T)  # one row per cell of the map
    fx, fy, first = fx[:, None], fy[:, None], y0 * w + x0
    upper = np.take(table, first, axis=0) * (1 - fx) + np.take(table, first + 1, axis=0) * fx
    lower = np.take(table, first + w, axis=0) * (1 - fx) + np.take(table, first + w + 1, axis=0) * fx
    out = np.zeros((len(pixel), len(scores)), dtype=np.float32)
    out[inside] = upper * (1 - fy) + lower * fy
    return out


@dataclass(frozen=True)
class Mounting:
    """Difference between the real position of the camera and the one the calibration file claims."""

    yaw: float = 0.0  # degrees; the camera is turned to the side around its own axis
    pitch: float = 0.0
    roll: float = 0.0
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0)  # metres: right, down, forward

    def matrix(self) -> np.ndarray:
        """(4, 4): from the camera frame of the calibration to the wrong one that is used instead."""
        a, b, c = np.radians([self.pitch, self.yaw, self.roll])
        about_x = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        about_y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
        about_z = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
        out = np.eye(4)
        out[:3, :3], out[:3, 3] = about_z @ about_x @ about_y, self.shift
        return out


@functools.lru_cache(maxsize=8192)
def _calibration(frame: int) -> tuple[kitti.Calibration, tuple[int, int]]:
    from .detections import image_size

    return kitti.calibration(frame), image_size(frame)


@dataclass(frozen=True)
class CameraPainter:
    """Fills the camera columns of LiDAR points from the stored scores.

    pictures  folder of stored scores: "clean", or one of the failures in faults.py
    mounting  error of the calibration that is used for the look-up
    off       the camera is switched off: all columns are zero
    """

    pictures: str = "clean"
    mounting: Mounting = Mounting()
    off: bool = False

    def __call__(self, frame: int, points: np.ndarray, scores: np.ndarray | None = None) -> np.ndarray:
        """Camera columns of the points; scores can be given if they were loaded before."""
        if self.off:
            return np.zeros((len(points), CAMERA_COLUMNS), dtype=np.float32)
        calib, size = _calibration(frame)
        camera = calib.to_camera(points[:, :3].astype(float))
        if self.mounting != Mounting():
            wrong = self.mounting.matrix()
            camera = camera @ wrong[:3, :3].T + wrong[:3, 3]
        pixel = calib.camera_to_pixel(camera)
        pixel[camera[:, 2] <= 0.1] = -1
        return look_up(stored_scores(frame, self.pictures) if scores is None else scores, pixel, size)


def stored_scores(frame: int, pictures: str = "clean") -> np.ndarray:
    """float32 (5, h, w) between 0 and 1."""
    return np.load(SCORES / pictures / f"{frame:06d}.npy").astype(np.float32) / 255


def clean_painter() -> CameraPainter:
    return CameraPainter()


def failing_painter(rng: np.random.Generator) -> CameraPainter:
    """The failures that the robust network sees during training: half of the frames are fine, in
    every fifth the camera is off, in the others it is mounted differently from what the calibration
    says. It never sees a late, blurred, dark or overexposed image before the final test."""
    chance = rng.random()
    if chance < 0.5:
        return CameraPainter()
    if chance < 0.7:
        return CameraPainter(off=True)
    return CameraPainter(
        mounting=Mounting(
            rng.uniform(-5, 5) * rng.random(),
            rng.normal(0, 0.3),
            rng.normal(0, 0.3),
            tuple(rng.normal(0, 0.1, 3).tolist()),
        )
    )


def image_network() -> ImageNetwork:
    """The frozen network with the fitted last layer, as stored in weights/."""
    network = ImageNetwork()
    network.load_state_dict(torch.load(WEIGHTS / "image_network.pt", weights_only=True))
    return network.eval().requires_grad_(False)
