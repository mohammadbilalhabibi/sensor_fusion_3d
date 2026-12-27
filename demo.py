"""Shows what a wrongly mounted camera does to the detector, on sample frames that are part of the repository.

    python demo.py                         all sample frames, camera turned by 2 degrees, pictures in output/
    python demo.py --yaw 1 --frame 1640    another angle, one frame

Every picture has three columns: LiDAR alone, LiDAR and camera, and the same detector while the
camera points in a slightly different direction than its calibration file says.
"""

import argparse
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ["FUSION3D_DATA"] = str(HERE / "examples")  # the sample frames, stored like the complete data set

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from fusion3d.camera import CameraPainter, Mounting  # noqa: E402
from fusion3d.config import COMPACT, WEIGHTS  # noqa: E402
from fusion3d.dataset import no_camera  # noqa: E402
from fusion3d.show import column, look_at_images  # noqa: E402
from fusion3d.train import load_model  # noqa: E402
from scripts.image_network import ready  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frame", type=int, help="number of a sample frame, see examples/compact/points")
    parser.add_argument("--yaw", type=float, default=2.0, help="angle error of the camera in degrees")
    parser.add_argument("--detector", choices=("fusion", "robust"), default="fusion")
    parser.add_argument("--out", type=Path, default=HERE / "output")
    args = parser.parse_args()
    begin, here = time.time(), sorted(int(p.stem) for p in (COMPACT / "points").glob("??????.npy"))
    if not here:
        raise SystemExit("there are no sample frames in examples/compact/points")
    if cv2.imread(str(COMPACT / "images" / f"{here[0]:06d}.jpg")) is None:
        raise SystemExit("OpenCV cannot open the pictures; on Windows use a folder without letters like ü in its path")
    frames = [args.frame] if args.frame is not None else here
    if not set(frames) <= set(here):
        parser.error(f"the sample frames are {here}")
    ready()
    look_at_images(frames)
    lidar, camera = load_model(WEIGHTS / "lidar_1.pt"), load_model(WEIGHTS / f"{args.detector}_1.pt")
    args.out.mkdir(parents=True, exist_ok=True)
    for frame in frames:
        turned = CameraPainter(mounting=Mounting(args.yaw))
        columns = [
            column("LiDAR only", frame, lidar, no_camera),
            column("LiDAR + camera", frame, camera, CameraPainter()),
            column(f"LiDAR + camera, camera turned by {args.yaw:g} deg", frame, camera, turned),
        ]
        picture = np.concatenate(columns, axis=1)
        path = args.out / f"{frame:06d}.png"
        cv2.imencode(".png", picture[..., ::-1])[1].tofile(path)  # works in every folder, unlike cv2.imwrite
        print(path)
    print(f"{len(frames)} frames in {time.time() - begin:.0f} s")
    print("White boxes: labels. Coloured points: what the image network says about them.")


if __name__ == "__main__":
    main()
