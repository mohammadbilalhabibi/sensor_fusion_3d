"""Runs the network over many frames and stores what it finds."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import kitti
from .config import CLASSES, COMPACT
from .dataset import Painter, batch, load_scene, network_inputs, no_camera
from .kitti_eval import Frame, prepare
from .model import LIDAR_COLUMNS, Detector
from .runtime import FastDetector
from .targets import Decoding, decode


@dataclass
class Detections:
    """Boxes (n, 7) in the LiDAR frame, class numbers and scores for a list of frames."""

    frames: list[int] = field(default_factory=list)
    boxes: list[np.ndarray] = field(default_factory=list)
    kinds: list[np.ndarray] = field(default_factory=list)
    scores: list[np.ndarray] = field(default_factory=list)

    def add(self, frame: int, boxes: np.ndarray, kinds: np.ndarray, scores: np.ndarray) -> None:
        self.frames.append(frame)
        self.boxes.append(boxes)
        self.kinds.append(kinds)
        self.scores.append(scores)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        draft = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            draft,
            frames=self.frames,
            count=[len(b) for b in self.boxes],
            boxes=np.concatenate([np.zeros((0, 7)), *self.boxes]).astype(np.float32),
            kinds=np.concatenate([np.zeros(0), *self.kinds]).astype(np.uint8),
            scores=np.concatenate([np.zeros(0), *self.scores]).astype(np.float32),
        )
        draft.replace(path)

    @staticmethod
    def load(path: Path) -> "Detections":
        with np.load(path) as data:
            ends = np.cumsum(data["count"])[:-1]
            return Detections(
                data["frames"].tolist(),
                np.split(data["boxes"], ends),
                np.split(data["kinds"], ends),
                np.split(data["scores"], ends),
            )

    def objects(self) -> list[kitti.Objects]:
        """The detections in the KITTI format, without those outside the image."""
        return [
            kitti.boxes_to_objects(
                b, np.array(CLASSES, dtype=object)[k.astype(int)], s, kitti.calibration(f), image_size(f)
            )
            for f, b, k, s in zip(self.frames, self.boxes, self.kinds, self.scores, strict=True)
        ]

    def with_labels(self) -> list[Frame]:
        """Ready for the metric in kitti_eval.py."""
        return prepare([kitti.labels(f) for f in self.frames], self.objects())


def load(path: Path) -> tuple[list[int], list[kitti.Objects]]:
    stored = Detections.load(path)
    return stored.frames, stored.objects()


def image_size(frame: int) -> tuple[int, int]:
    """(width, height) without reading the whole image."""
    with Image.open(COMPACT / "images" / f"{frame:06d}.jpg") as image:
        return image.size


def detect_many(
    models: list[Detector | FastDetector],
    frames: list[int],
    painters: list[Painter],
    lasers: int = 64,
    how: Decoding = Decoding(),
    workers: int = 1,
) -> list[list[Detections]]:
    """What every model finds in the given frames with every painter: result[model][painter]. A frame is loaded
    and sorted only once and painted once per painter; workers: frames that are computed at the same time."""
    for model in models:
        if isinstance(model, Detector):
            model.eval()

    @torch.inference_mode()
    def look(frame: int) -> list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        scene, answers = load_scene(frame, lasers=lasers), [[] for _ in models]
        points, *rest = batch([network_inputs(scene.points, scene.paint)])
        for painter in painters:
            points[:, LIDAR_COLUMNS:] = torch.from_numpy(painter(frame, scene.points))
            for model, own in zip(models, answers, strict=True):
                heat, box = model(points, *rest)
                own.append(decode(heat[0].numpy(), box[0].numpy(), how))
        return answers

    found = [[Detections() for _ in painters] for _ in models]
    with ThreadPoolExecutor(workers) as pool:
        for frame, answers in zip(frames, pool.map(look, frames), strict=True):
            for model in range(len(models)):
                for one, answer in zip(found[model], answers[model], strict=True):
                    one.add(frame, *answer)
    return found


def detect_all(
    model: Detector | FastDetector,
    frames: list[int],
    painters: list[Painter],
    lasers: int = 64,
    how: Decoding = Decoding(),
    workers: int = 1,
) -> list[Detections]:
    """Finds the objects in the given frames, once with every painter."""
    return detect_many([model], frames, painters, lasers, how, workers)[0]


def detect(
    model: Detector | FastDetector,
    frames: list[int],
    painter: Painter = no_camera,
    lasers: int = 64,
    how: Decoding = Decoding(),
) -> Detections:
    """Finds the objects in the given frames."""
    return detect_all(model, frames, [painter], lasers, how)[0]
