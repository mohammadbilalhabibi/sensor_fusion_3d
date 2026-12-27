"""Pictures of a frame: 3D boxes in the camera image and the scene seen from above."""

import cv2
import numpy as np

from .config import CLASSES, X_RANGE, Y_RANGE
from .geometry import box_corners
from .kitti import Calibration, clipped_edges

COLOURS = {"Car": (255, 170, 60), "Pedestrian": (80, 200, 255), "Cyclist": (150, 235, 90)}  # red, green, blue
TRUTH = (245, 245, 245)
GREY = (150, 150, 150)


def colour(name: str) -> tuple[int, int, int]:
    return COLOURS.get(name, GREY)


def camera_view(
    image: np.ndarray,
    boxes: np.ndarray,
    names: list[str] | np.ndarray,
    calib: Calibration,
    one_colour: tuple[int, int, int] | None = None,
    width: int = 2,
) -> np.ndarray:
    """The image with the edges of the boxes (LiDAR frame) drawn on top."""
    picture = np.ascontiguousarray(image).copy()
    if not len(boxes):
        return picture
    ends, seen = clipped_edges(np.asarray(boxes, dtype=float), calib)
    order = np.argsort(-np.asarray(boxes)[:, 0])  # far boxes first
    for i in order:
        for (a, b), ok in zip(ends[i], seen[i], strict=True):
            if ok and np.abs(np.concatenate([a, b])).max() < 5000:
                start, stop = (tuple(int(round(v * 8)) for v in p) for p in (a, b))
                cv2.line(picture, start, stop, one_colour or colour(names[i]), width, cv2.LINE_AA, 3)
    return picture


def top_view(
    points: np.ndarray,
    boxes: np.ndarray,
    names: list[str] | np.ndarray,
    scale: float = 10.0,
    truth: np.ndarray | None = None,
    tint: np.ndarray | None = None,
    x_range: tuple[float, float] = X_RANGE,
    y_range: tuple[float, float] = Y_RANGE,
) -> np.ndarray:
    """The scene from above, driving direction to the right, left side of the car on top.

    points (n, 3+); tint (n, 3) gives every point a colour; truth are labelled boxes (white).
    """
    width, height = round((x_range[1] - x_range[0]) * scale), round((y_range[1] - y_range[0]) * scale)
    picture = np.full((height, width, 3), (24, 26, 30), dtype=np.uint8)

    def place(xy: np.ndarray) -> np.ndarray:
        return np.stack([(xy[..., 0] - x_range[0]) * scale, (y_range[1] - xy[..., 1]) * scale], axis=-1)

    centre = place(np.array([0.0, 0.0]))
    for metres in range(10, 60, 10):
        cv2.circle(picture, tuple(int(v) for v in centre), int(metres * scale), (52, 56, 62), 1, cv2.LINE_AA)
    if len(points):
        spot = np.floor(place(points[:, :2])).astype(int)
        ok = (spot[:, 0] >= 0) & (spot[:, 0] < width) & (spot[:, 1] >= 0) & (spot[:, 1] < height)
        if tint is None:
            level = np.clip((points[:, 2] + 2.0) / 3.0, 0, 1)[:, None]
            tint = (90 + 120 * level) * np.array([[0.85, 0.95, 1.0]])
        picture[spot[ok, 1], spot[ok, 0]] = tint[ok].astype(np.uint8)
    for group, fixed in ((truth, TRUTH), (boxes, None)):
        if group is None or not len(group):
            continue
        corners = place(box_corners(group)[:, :4, :2])
        for i, c in enumerate(corners):
            shade = fixed or colour(names[i])
            cv2.polylines(picture, [np.round(c * 8).astype(np.int32)], True, shade, 1 if fixed else 2, cv2.LINE_AA, 3)
            front, middle = (c[0] + c[3]) / 2, c.mean(axis=0)  # a line from the middle to the front
            cv2.line(
                picture,
                tuple(np.round(middle * 8).astype(int).tolist()),
                tuple(np.round(front * 8).astype(int).tolist()),
                shade,
                1 if fixed else 2,
                cv2.LINE_AA,
                3,
            )
    return picture


def write(
    picture: np.ndarray,
    text: str,
    at: tuple[int, int],
    size: float = 0.6,
    shade: tuple[int, int, int] = (240, 240, 240),
    weight: int = 1,
) -> None:
    """Text with a dark outline, directly into the picture."""
    cv2.putText(picture, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, (15, 15, 15), weight + 3, cv2.LINE_AA)
    cv2.putText(picture, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, shade, weight, cv2.LINE_AA)


def save(path: str, picture: np.ndarray) -> None:
    cv2.imwrite(str(path), picture[..., ::-1])


def legend(names: tuple[str, ...] = CLASSES) -> dict[str, tuple[int, int, int]]:
    return {n: colour(n) for n in names}
