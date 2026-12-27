"""Notices at run time that the camera is turned, and corrects it: no labels, no trained network.

    python -m fusion3d.watch --frames dev      computes the curves of the frames that are missing and measures the check
    python -m fusion3d.watch --frames test     the same for the test split, needed before fusion3d.study

Where the LiDAR sees a jump in distance (a pole, the side of a car) the picture usually has a vertical
edge. If the camera is turned, the jumps are projected beside the edges. So the angle at which both
fit best shows the error of the mounting. One picture can be misleading; the scores of the last
pictures of the drive are added. The idea is from Levinson and Thrun, "Automatic online calibration
of cameras and lasers" (RSS 2013); this is a small version of it for one angle.
"""

import argparse
import functools
import json
from pathlib import Path

import cv2
import numpy as np

from . import kitti
from .camera import CameraPainter, Mounting
from .config import DATA, RESULTS
from .convert import read_image, read_points
from .dataset import available

STEP = 0.1  # degrees
ANGLES = np.round(np.arange(-110, 111) * STEP, 1)  # errors up to 5 degrees, corrected by up to 6
WINDOW = 6.0  # degrees; corrections that are tried
JUMP = 0.5  # metres
PICTURES = 5  # the last pictures of the drive that decide together
CLEAR = 1.5  # how much better the best angle must fit than all others that are more than 1 degree away
CURVES = DATA / "watch"
EXACT = Mounting()
EDGE_WIDTHS = (1.5, 4.0, 10.0)  # pixels: fine edges for the exact angle, wide ones to find the way there


def jumps(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points (n, 5) of which a neighbour on the same laser is much farther away, and how much they count."""
    around, away = np.arctan2(points[:, 1], points[:, 0]), np.linalg.norm(points[:, :3], axis=1)
    order = np.lexsort((around, points[:, 4]))
    around, away, laser = around[order], away[order], points[order, 4]
    step = np.where((np.diff(laser) == 0) & (np.diff(around) < np.radians(0.6)), np.diff(away), 0)
    behind = np.maximum(np.concatenate([step, [0]]), np.concatenate([[0], -step]))
    found = behind > JUMP
    return points[order[found], :3], np.sqrt(np.minimum(behind[found], 5.0))


def vertical_edges(image: np.ndarray) -> np.ndarray:
    """float32 (h, w): strength of the change from left to right, blurred with several widths and added."""
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grey = cv2.GaussianBlur(np.log1p(grey), (0, 0), 1.0)  # logarithm: shadows count as much as bright areas
    change = np.minimum(np.abs(cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3)), 0.5)
    maps = [cv2.GaussianBlur(change, (0, 0), sigmaX=s, sigmaY=2.0) for s in EDGE_WIDTHS]
    return sum(m / (m.mean() + 1e-6) for m in maps) / len(maps)


def fit_curve(frame: int, unknown: Mounting = EXACT) -> np.ndarray:
    """How well jumps and edges fit if the camera is turned by each of ANGLES; mean 0, spread 1.
    All zeros if the frame has too few jumps. unknown: another error that the check does not look for."""
    points, weight = jumps(read_points(frame))
    image, calib = read_image(frame), kitti.calibration(frame)
    if len(points) < 50:
        return np.zeros(len(ANGLES), dtype=np.float32)
    edges, camera, curve = vertical_edges(image), calib.to_camera(points.astype(float)), []
    camera = camera @ unknown.matrix()[:3, :3].T + unknown.matrix()[:3, 3]
    for angle in ANGLES:
        pixel = calib.camera_to_pixel(camera @ Mounting(yaw=angle).matrix()[:3, :3].T).astype(np.float32)
        value = cv2.remap(edges, pixel[None, :, 0], pixel[None, :, 1], cv2.INTER_LINEAR, borderValue=-1)[0]
        inside = value >= 0
        curve.append((value[inside] * weight[inside]).sum() / weight[inside].sum() if inside.any() else 0)
    curve = np.array(curve)
    return ((curve - curve.mean()) / (curve.std() + 1e-6)).astype(np.float32)


def recent(curves: dict[int, np.ndarray], pictures: int) -> dict[int, np.ndarray]:
    """For every frame the sum of the curves of the last `pictures` frames of its drive (itself included)."""
    place, result, history = kitti.drives(), {}, []
    for frame in sorted(curves, key=place.get):
        if history and place[history[-1]][0] != place[frame][0]:
            history = []
        history = [*history, frame][-pictures:]
        result[frame] = np.sum([curves[f] for f in history], axis=0)
    return result


def remaining(curve: np.ndarray, error: float = 0.0) -> tuple[float, float]:
    """The camera is really turned by `error` degrees and gets corrected by the best angle within WINDOW.
    Returns the error that is left then, and how clear the decision was (see CLEAR)."""
    near = np.abs(ANGLES - error) <= WINDOW + 1e-6
    best = np.flatnonzero(near)[curve[near].argmax()]
    others = near & (np.abs(ANGLES - ANGLES[best]) > 1)
    return float(ANGLES[best]), float(curve[best] - curve[others].max())


def curves_of(name: str, frames: list[int]) -> dict[int, np.ndarray]:
    """The curves of the given frames; they are computed once and then kept in watch/<name>.npz."""
    path, known = CURVES / f"{name}.npz", {}
    if path.exists():
        with np.load(path) as f:
            known = dict(zip(f["frames"].tolist(), f["curves"], strict=True))
    missing = [f for f in frames if f not in known]
    for i, frame in enumerate(missing, start=1):
        known[frame] = fit_curve(frame)
        if i % 500 == 0 or i == len(missing):
            CURVES.mkdir(parents=True, exist_ok=True)
            draft = path.with_suffix(".tmp.npz")
            np.savez_compressed(draft, frames=list(known), curves=np.stack(list(known.values())))
            draft.replace(path)
            print(f"{i} of {len(missing)} curves", flush=True)
    return {f: known[f] for f in frames}


@functools.lru_cache(maxsize=1)
def test_curves() -> dict[int, np.ndarray]:
    """Always from the complete test split, because the last pictures of a drive must not depend on the download."""
    frames = kitti.splits()["test"]
    if len(available(frames)) < len(frames):
        raise SystemExit("the check at run time needs all test frames")
    return recent(curves_of("test", frames), PICTURES)


class RepairedPainter:
    """The camera is turned by `error` degrees, but the check corrects it. If it is not sure, the camera is off."""

    def __init__(self, error: float) -> None:
        self.left = {f: remaining(c, error) for f, c in test_curves().items()}

    def __call__(self, frame: int, points: np.ndarray) -> np.ndarray:
        angle, clear = self.left[frame]
        return CameraPainter(mounting=Mounting(yaw=angle), off=clear < CLEAR)(frame, points)


def quality(curves: dict[int, np.ndarray]) -> dict:
    """How large the error is after the correction, for decisions from 1, 5 and 20 pictures. KITTI's own
    calibration counts as the truth, although it has a small error, too."""
    result = {}
    for pictures in (1, PICTURES, 20):
        summed = recent(curves, pictures)
        left = [remaining(c, e) for c in summed.values() for e in (-3.0, 0.0, 3.0)]
        error, clear = np.abs([a for a, _ in left]), np.array([c for _, c in left]) >= CLEAR
        result[f"{pictures} pictures"] = {
            "clear_percent": round(100 * float(clear.mean()), 1),
            "median_error": round(float(np.median(error[clear])), 2),
            **{f"within_{w:g}_percent": round(100 * float((error[clear] <= w).mean()), 1) for w in (0.25, 0.5, 1)},
            "wrong_and_clear_percent": round(100 * float((clear & (error > 1)).mean()), 2),
        }
    return {"frames": len(curves), "best_angle_of_all": remaining(np.sum(list(curves.values()), axis=0))[0], **result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", choices=("fit", "dev", "test"), required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    measured = quality(curves_of(args.frames, available(kitti.splits()[args.frames])))
    print(json.dumps(measured, indent=1))
    file: Path = RESULTS / "watch.json"
    RESULTS.mkdir(exist_ok=True)
    known = json.loads(file.read_text()) if file.exists() else {"pictures": PICTURES, "clear": CLEAR}
    file.write_text(json.dumps(known | {args.frames: measured}, indent=1) + "\n")


if __name__ == "__main__":
    main()
