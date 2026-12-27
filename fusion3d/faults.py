"""Pictures of a camera that does not work as it should, for the failure study.

The strength of each failure was fixed before any detector saw the pictures.
None of these pictures is used in training. A wrong mounting of the camera needs no picture: it is
only another place to look, see Mounting in camera.py.
"""

from collections.abc import Callable

import cv2
import numpy as np

from . import kitti
from .config import COMPACT
from .convert import read_image

EXPOSURE = {"dark": 1 / 16, "bright": 16.0}  # four stops too dark, four stops too bright
BLUR = 5.0  # sigma of the blur in pixels: a dirty or wet lens
FROZEN = (10, 100)  # a frozen camera shows a picture that is one to ten seconds old


def exposed(image: np.ndarray, factor: float, rng: np.random.Generator) -> np.ndarray:
    """The picture with more or less light, with the noise of the sensor and values cut off at white."""
    light = (image / 255.0) ** 2.2 * factor + rng.normal(0, 0.0015, image.shape)
    return (np.clip(light, 0, 1) ** (1 / 2.2) * 255).round().astype(np.uint8)


def blurred(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), BLUR)


def noise(image: np.ndarray) -> np.ndarray:
    """A broken sensor: the same random picture for every frame."""
    return np.random.default_rng(0).integers(0, 256, image.shape, dtype=np.uint8)


def earlier_frame(frame: int) -> int:
    """The newest test frame of the same drive that is one to ten seconds older. In the first second
    of a drive there is none; then the answer is the frame itself."""
    drives, (drive, picture) = kitti.drives(), kitti.drives()[frame]
    old = [
        (drives[f][1], f)
        for f in kitti.splits()["test"]
        if drives[f][0] == drive and FROZEN[0] <= picture - drives[f][1] <= FROZEN[1]
    ]
    return max(old)[1] if old else frame


def late_image(frame: int, steps: int) -> np.ndarray:
    """The real picture that the camera took `steps` tenths of a second before the frame."""
    return cv2.imread(str(COMPACT / "images_before" / f"{frame:06d}_{steps:02d}.jpg"), cv2.IMREAD_COLOR)[..., ::-1]


PICTURES: dict[str, Callable[[int], np.ndarray]] = {
    "clean": read_image,
    "black": lambda frame: np.zeros_like(read_image(frame)),
    "noise": lambda frame: noise(read_image(frame)),
    "blurred": lambda frame: blurred(read_image(frame)),
    "dark": lambda frame: exposed(read_image(frame), EXPOSURE["dark"], np.random.default_rng(frame)),
    "bright": lambda frame: exposed(read_image(frame), EXPOSURE["bright"], np.random.default_rng(frame)),
    "frozen": lambda frame: read_image(earlier_frame(frame)),
    "late_100": lambda frame: late_image(frame, 1),
    "late_300": lambda frame: late_image(frame, 3),
}
SAME_FOR_ALL = ("black", "noise")  # one answer of the image network is enough for all frames
