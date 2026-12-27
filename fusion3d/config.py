"""The few settings that all modules share: folders, classes and the bird's-eye-view grid."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _data_folder() -> Path:
    """Data, caches and training runs need about 10 GB. They are in ./data, or in the folder named by
    the environment variable FUSION3D_DATA or by the first line of the file data_folder.txt."""
    note = ROOT / "data_folder.txt"
    return Path(os.environ.get("FUSION3D_DATA") or (note.read_text().strip() if note.exists() else ROOT / "data"))


DATA = _data_folder()
RAW = DATA / "raw"  # files from KITTI
COMPACT = DATA / "compact"  # what this project needs of them, much smaller
SCORES = DATA / "scores"  # stored output of the image network
RUNS = DATA / "runs"  # checkpoints and training logs
DETECTIONS = DATA / "detections"
RESULTS = ROOT / "results"  # measured numbers (JSON), part of the repository
WEIGHTS = ROOT / "weights"  # final network weights, part of the repository

CLASSES = ("Car", "Pedestrian", "Cyclist")

# Bird's-eye-view grid in the LiDAR frame: x forward, y left, z up, in metres.
X_RANGE = (0.0, 51.2)
Y_RANGE = (-25.6, 25.6)
Z_RANGE = (-3.0, 1.5)  # the LiDAR sits 1.73 m above the road
CELL = 0.2  # side of an input cell
STRIDE = 2  # an output cell is STRIDE input cells wide
GRID = (round((X_RANGE[1] - X_RANGE[0]) / CELL), round((Y_RANGE[1] - Y_RANGE[0]) / CELL))
