"""Runs the frozen image network once per picture and stores its scores (84 kB per picture).

python -m fusion3d.store_scores                                   all frames that are there
python -m fusion3d.store_scores --pictures blurred dark bright    failures, for the frames of the failure study

Every folder of scores remembers the checksum of the image network. After a new fit of its last layer
the old scores are useless, and this program refuses to mix them with new ones. Fitting frames get the
scores of a last layer that never saw their drive, see camera.ImageNetwork.
"""

import argparse
import hashlib
import time

import numpy as np
import torch
from torch import Tensor, nn

from . import kitti
from .camera import INPUT, ImageNetwork, image_network, network_image, quarter_of_drive
from .config import SCORES, WEIGHTS
from .dataset import available
from .faults import PICTURES, SAME_FOR_ALL
from .runtime import runner


class AllScores(nn.Module):
    """The image network with the answers of all its last layers."""

    def __init__(self, network: ImageNetwork) -> None:
        super().__init__()
        self.network = network

    def forward(self, image: Tensor) -> Tensor:
        return self.network.all_scores(image)


def layer_for(frame: int) -> int:
    """0: the normal last layer; 1 to 4: the one that was fitted without the drive of this frame."""
    return 1 + quarter_of_drive().get(kitti.drives()[frame][0], -1)


def store(frames: list[int], pictures: str) -> int:
    """Computes the missing files; returns how many were written."""
    folder, network_file = SCORES / pictures, WEIGHTS / "image_network.pt"
    folder.mkdir(parents=True, exist_ok=True)
    there, note = {p.stem for p in folder.glob("??????.npy")}, folder / "network.txt"
    own = hashlib.sha256(network_file.read_bytes()).hexdigest()
    if there and (note.read_text() if note.exists() else "") != own:
        raise SystemExit(f"{folder} holds the scores of another image network, move or delete this folder first")
    note.write_text(own)
    missing = [f for f in frames if f"{f:06d}" not in there]
    if not missing:
        return 0
    network, begin, common = runner(AllScores(image_network()), (1, 3, *INPUT)), time.time(), None
    for n, frame in enumerate(missing, start=1):
        if pictures in SAME_FOR_ALL and common is not None:
            scores = common
        else:
            answer = network(network_image(PICTURES[pictures](frame)))[0][layer_for(frame)]
            scores = common = np.round(answer * 255).astype(np.uint8)
        draft = folder / f"{frame:06d}.tmp.npy"
        np.save(draft, scores)
        draft.replace(folder / f"{frame:06d}.npy")
        if n % 500 == 0 or n == len(missing):
            seconds = (time.time() - begin) / n
            print(f"{time.strftime('%H:%M')} {pictures}: {n} of {len(missing)}, {seconds:.2f} s each", flush=True)
    return len(missing)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pictures", nargs="+", choices=list(PICTURES), default=["clean"])
    parser.add_argument("--splits", nargs="+", choices=("fit", "dev", "test"), default=["fit", "dev", "test"])
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for pictures in args.pictures:
        everything = [f for name in args.splits for f in kitti.splits()[name]]
        store(available(everything if pictures == "clean" else kitti.study_frames()), pictures)


if __name__ == "__main__":
    main()
