"""The KITTI metric, written from the rules in the official `evaluate_object.cpp`.

Average precision (AP) is the mean precision at 40 recall steps, for boxes seen from above ("bev")
and in space ("3d"). A detection is right if it overlaps a labelled box by more than 0.7 (cars) or
0.5 (pedestrians, cyclists). Some labels neither help nor hurt: vans when cars are counted, sitting
persons when pedestrians are counted, and objects that are too small, hidden or cut off for the
difficulty level. The same code also measures by the distance between box centres ("distance").

`DontCare` regions: the official code uses them only for boxes in the image. Their 3D position is a
dummy value, so in "bev" and "3d" a detection inside such a region counts as a false alarm. The
distance metric, which is not part of the official one, does leave these detections out.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .config import CLASSES
from .geometry import iou_matrix
from .kitti import Objects

LEVELS = ("easy", "moderate", "hard")
MIN_HEIGHT = (40, 25, 25)  # pixels in the image
MAX_OCCLUSION = (0, 1, 2)
MAX_TRUNCATION = (0.15, 0.30, 0.50)
MIN_OVERLAP = {"Car": 0.7, "Pedestrian": 0.5, "Cyclist": 0.5}
NEIGHBOUR = {"Car": "Van", "Pedestrian": "Person_sitting"}
STEPS = 40  # recall steps
DISTANCES = (0.5, 1.0, 2.0, 4.0)  # metres, for the second metric

COUNTED, IGNORED, OTHER = 0, 1, 2


@dataclass
class Frame:
    """Labels and detections of one frame with everything that does not depend on class or level."""

    truth: Objects
    found: Objects
    bev: np.ndarray  # (found, truth) overlap seen from above
    full: np.ndarray  # (found, truth) overlap in 3D
    distance: np.ndarray  # (found, truth) metres between the centres on the ground
    dontcare: np.ndarray  # (found,) more than half of the image box lies in a DontCare region

    def similarity(self, metric: str, metres: float = 2.0) -> np.ndarray:
        """Matrix in which a larger value is a better fit; with "distance", 0.5 means `metres` apart."""
        if metric == "distance":
            return 1 - self.distance / (2 * metres)
        return {"bev": self.bev, "3d": self.full}[metric]


def _flat_boxes(o: Objects) -> np.ndarray:
    """Boxes for the overlap code, still in the camera frame: ground plane (x, z), height upwards."""
    h, w, length = o.size.T
    return np.column_stack([o.location[:, 0], o.location[:, 2], h / 2 - o.location[:, 1], length, w, h, -o.rotation_y])


def _covered(found: Objects, truth: Objects) -> np.ndarray:
    regions = truth.box2d[truth.name == "DontCare"]
    if not len(regions) or not len(found):
        return np.zeros(len(found), dtype=bool)
    a, b = found.box2d[:, None], regions[None]
    side = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None)
    area = np.prod(found.box2d[:, 2:] - found.box2d[:, :2], axis=1)
    return (side.prod(axis=2) / np.maximum(area, 1e-9)[:, None]).max(axis=1) > 0.5


def prepare(truth: list[Objects], found: list[Objects]) -> list[Frame]:
    """Pairs labels and detections of the same frames and computes all overlaps."""
    frames = []
    for t, f in zip(truth, found, strict=True):
        a, b = _flat_boxes(f), _flat_boxes(t)
        b[t.name == "DontCare"] = [1e6, 1e6, 0, 1, 1, 1, 0]  # dummy boxes, far away from everything
        bev, full = iou_matrix(a, b)
        gap = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
        frames.append(Frame(t, f, bev, full, gap, _covered(f, t)))
    return frames


def states(
    frame: Frame, name: str, level: int, reach: tuple[float, float] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Role of every label and every detection: COUNTED, IGNORED or OTHER (= does not take part).

    reach: only objects between these distances from the car count, all others are ignored.
    """
    t, f = frame.truth, frame.found
    small = t.box2d[:, 3] - t.box2d[:, 1] <= MIN_HEIGHT[level]
    hard = small | (t.occlusion > MAX_OCCLUSION[level]) | (t.truncation > MAX_TRUNCATION[level])
    truth = np.where(
        t.name == name, np.where(hard, IGNORED, COUNTED), np.where(t.name == NEIGHBOUR.get(name, "-"), IGNORED, OTHER)
    )
    low = np.abs(f.box2d[:, 1] - f.box2d[:, 3]).astype(int) < MIN_HEIGHT[level]  # whole pixels, as in the C++ code
    found = np.where(low, IGNORED, np.where(f.name == name, COUNTED, OTHER))
    if reach is not None:
        for o, state in ((t, truth), (f, found)):
            away = np.hypot(o.location[:, 0], o.location[:, 2])
            state[((away < reach[0]) | (away >= reach[1])) & (state == COUNTED)] = IGNORED
    return truth, found


def match(
    similar: np.ndarray,
    truth: np.ndarray,
    found: np.ndarray,
    scores: np.ndarray,
    least: float,
    best_score: bool = False,
) -> tuple[list[float], np.ndarray]:
    """Gives every label at most one detection, in the order of the label file.

    Returns the scores of the right detections and a mask of all detections that got a label.
    With best_score a label takes its detection with the highest score (needed to find the score
    limits), otherwise the one that fits best, where detections that count go before ignored ones.
    """
    hits, taken = [], np.zeros(len(found), dtype=bool)
    for j in np.flatnonzero(truth != OTHER):
        ok = np.flatnonzero((similar[:, j] > least) & (found != OTHER) & ~taken)
        if not len(ok):
            continue
        if best_score:
            i = ok[scores[ok].argmax()]
        else:
            counted = ok[found[ok] == COUNTED]
            i = counted[similar[counted, j].argmax()] if len(counted) else ok[0]
        taken[i] = True
        if truth[j] == COUNTED and found[i] == COUNTED:
            hits.append(float(scores[i]))
    return hits, taken


def score_limits(hits: np.ndarray, total: int) -> np.ndarray:
    """The scores at which recall comes closest to 0, 1/40, 2/40, ... (at most 41 values)."""
    hits, limits, target = np.sort(hits)[::-1], [], 0.0
    for i, score in enumerate(hits):
        last = i == len(hits) - 1
        here, following = (i + 1) / total, (i + 1 if last else i + 2) / total
        if following - target < target - here and not last:
            continue
        limits.append(score)
        target += 1 / STEPS
    return np.array(limits)


@dataclass
class Counts:
    """Right detections and false alarms of every frame at given score limits."""

    limits: np.ndarray  # (k,)
    right: np.ndarray  # (frames, k)
    false: np.ndarray  # (frames, k)
    total: np.ndarray  # (frames,) labels that should be found

    def average_precision(self, points: int = STEPS) -> float:
        """AP in percent, as in the official code. It used 11 recall points (0, 0.1, ..., 1) until 2019;
        many older tables are still made that way, and their values are a little higher or lower."""
        right, false = self.right.sum(axis=0), self.false.sum(axis=0)
        precision = right / np.maximum(right + false, 1)
        best = np.maximum.accumulate(precision[::-1])[::-1]  # best precision at this or a higher recall
        used = best[:: STEPS // 10] if points == 11 else best[1 : STEPS + 1]
        return 100 * float(used.sum()) / points


def count(
    frames: list[Frame],
    name: str,
    level: int,
    metric: str = "3d",
    metres: float = 2.0,
    reach: tuple[float, float] | None = None,
    limits: int | None = None,
) -> Counts:
    """Counts for one class and level at the score limits of the official recall steps, or at so many limits
    that are spread evenly over the right detections."""
    least = 0.5 if metric == "distance" else MIN_OVERLAP[name]
    parts = []
    for frame in frames:
        truth, found = states(frame, name, level, reach)
        rows = np.flatnonzero(found != OTHER)  # most detections belong to other classes
        parts.append(
            (
                frame.similarity(metric, metres)[rows],
                truth,
                found[rows],
                frame.found.score[rows],
                frame.dontcare[rows] if metric == "distance" else np.zeros(len(rows), dtype=bool),
            )
        )
    total = np.array([(p[1] == COUNTED).sum() for p in parts], dtype=int)
    hits = np.array([h for s, t, f, c, _ in parts for h in match(s, t, f, c, least, best_score=True)[0]])
    if limits is None:
        chosen = score_limits(hits, max(int(total.sum()), 1))
    else:
        ranks = np.unique(np.round(np.linspace(0, len(hits) - 1, limits)).astype(int)) if len(hits) else []
        chosen = np.sort(hits)[::-1][ranks] if len(hits) else np.ones(1)
    right, false = np.zeros((len(frames), len(chosen)), dtype=int), np.zeros((len(frames), len(chosen)), dtype=int)
    for n, (similar, truth, found, scores, skip) in enumerate(parts):
        if not len(found) or not len(chosen):
            continue
        kept = (scores[None] >= chosen[:, None]).sum(axis=1)  # equal numbers mean equal sets
        order = np.argsort(-scores, kind="stable")
        for k in np.unique(kept):
            use = np.sort(order[:k])
            hits, taken = match(similar[use], truth, found[use], scores[use], least)
            right[n, kept == k] = len(hits)
            false[n, kept == k] = np.sum(~taken & (found[use] == COUNTED) & ~skip[use])
    return Counts(chosen, right, false, total)


def evaluate(
    frames: list[Frame],
    metrics: tuple[str, ...] = ("3d", "bev"),
    names: tuple[str, ...] = CLASSES,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """AP in percent: result[metric][class][level]; "distance" is the mean over 0.5, 1, 2 and 4 m."""
    result: dict = {}
    for metric in metrics:
        for name in names:
            for level, word in enumerate(LEVELS):
                if metric == "distance":
                    value = np.mean([count(frames, name, level, metric, m).average_precision() for m in DISTANCES])
                else:
                    value = count(frames, name, level, metric).average_precision()
                result.setdefault(metric, {}).setdefault(name, {})[word] = float(value)
            if progress:
                progress(f"{metric} {name} {result[metric][name]}")
    return result
