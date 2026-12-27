"""Puts weights/image_network.pt together, which would be too large for this repository.

    python -m scripts.image_network            demo.py does this by itself when the file is missing
    python -m scripts.image_network --split    after a new fit: stores only the fitted layers again

The network itself is unchanged and comes from torchvision (13 MB, one download). Only its last layer and the four
layers for the training frames are my own; these 4,225 numbers are in weights/image_layers.pt.
"""

import argparse
import tempfile
from pathlib import Path

import torch

from fusion3d.camera import ImageNetwork, image_network
from fusion3d.config import WEIGHTS

URL = "https://download.pytorch.org/models/lraspp_mobilenet_v3_large-d234d4ea.pth"  # the name holds its checksum
OWN = ("readout", "held_out")


def split() -> None:
    """Stores the layers that fusion3d.fit_readout has fitted."""
    layers = {k: v for k, v in image_network().state_dict().items() if k.startswith(OWN)}
    torch.save(layers, WEIGHTS / "image_layers.pt")


def build(pretrained: Path | None = None) -> None:
    """Writes the complete network. Without a path it loads the file of torchvision and checks it."""
    layers = torch.load(WEIGHTS / "image_layers.pt", weights_only=True)
    with tempfile.TemporaryDirectory() as folder:
        if pretrained is None:
            torch.hub.load_state_dict_from_url(URL, folder, check_hash=True, weights_only=True)
            pretrained = Path(folder) / URL.rsplit("/", 1)[1]
        network = ImageNetwork(pretrained)
    network.load_state_dict(network.state_dict() | layers)
    torch.save(network.state_dict(), WEIGHTS / "image_network.pt")


def ready() -> None:
    """For programs that need the network: builds it once."""
    if not (WEIGHTS / "image_network.pt").exists():
        print("The image network is loaded from download.pytorch.org (13 MB, only this time).")
        build()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", action="store_true")
    split() if parser.parse_args().split else ready()


if __name__ == "__main__":
    main()
