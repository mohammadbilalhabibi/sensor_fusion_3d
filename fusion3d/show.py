"""One frame as a picture: camera image above, view from above below, with the boxes that a detector finds."""

import cv2
import numpy as np
import torch

from . import draw, kitti
from .camera import image_network, network_image
from .config import CLASSES, SCORES
from .convert import read_image, read_points
from .dataset import Painter
from .detections import detect
from .model import Detector

SCALE = 9.0  # pixels per metre in the view from above
SHOWN = 0.35  # smallest score of a box in the pictures


def look_at_images(frames: list[int]) -> None:
    """Runs the image network once for every frame and stores its scores."""
    network, folder = image_network(), SCORES / "clean"
    folder.mkdir(parents=True, exist_ok=True)
    for frame in frames:
        with torch.inference_mode():
            scores = network(torch.from_numpy(network_image(read_image(frame))))[0].numpy()
        np.save(folder / f"{frame:06d}.npy", np.round(scores * 255).astype(np.uint8))


def column(title: str, frame: int, model: Detector, painter: Painter, width: int = 620) -> np.ndarray:
    """One column of the picture: camera image above, view from above below, both with the found boxes."""
    found = detect(model, [frame], painter)
    good = found.scores[0] >= SHOWN
    boxes, names = found.boxes[0][good], [CLASSES[k] for k in found.kinds[0][good]]
    calib, objects = kitti.calibration(frame), kitti.labels(frame)
    truth = kitti.boxes_to_lidar(objects[np.isin(objects.name, CLASSES)], calib)
    points = read_points(frame)
    paint = painter(frame, points)
    tint = np.full((len(points), 3), 105.0)
    for columns, name in (((1, 2), "Car"), ((3,), "Pedestrian"), ((4,), "Cyclist")):  # colour of the image's answer
        share = paint[:, columns].sum(axis=1, keepdims=True)
        tint = tint * (1 - share) + share * np.array(draw.colour(name))
    view = draw.camera_view(read_image(frame), boxes, names, calib)
    view = cv2.resize(view, (width, round(view.shape[0] * width / view.shape[1])), interpolation=cv2.INTER_AREA)
    above = draw.top_view(points, boxes, names, SCALE, truth, tint, (0.0, 51.2), (-15.0, 15.0))
    above = cv2.resize(above, (width, round(above.shape[0] * width / above.shape[1])), interpolation=cv2.INTER_AREA)
    bar = np.full((34, width, 3), 24, dtype=np.uint8)
    draw.write(bar, title, (10, 23), 0.55)
    return np.concatenate([bar, view, above])
