"""Makes docs/demo.gif: a continuous test drive while the calibration of the camera slips slowly.

    python -m scripts.animation --drive 2011_09_29_drive_0071 --first 0 --number 120

The single frames of the data set are not a film, so this script loads a piece of the original recording
(KITTI raw data, about 3 MB per picture) into its own small data folder <data>/drive. The heads of near people are
blurred in the drawn pictures; the detectors and the check still see the original ones.
"""

import argparse
import importlib
import io
import json
import os
import zipfile

from fusion3d import config

os.environ["FUSION3D_DATA"] = str(config.DATA / "drive")
importlib.reload(config)  # everything below works in this folder

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from fusion3d import kitti, show  # noqa: E402
from fusion3d.camera import CameraPainter, Mounting  # noqa: E402
from fusion3d.config import COMPACT, RAW, RESULTS, ROOT, WEIGHTS  # noqa: E402
from fusion3d.convert import convert, read_image, read_points  # noqa: E402
from fusion3d.dataset import no_camera  # noqa: E402
from fusion3d.download import BUCKET, files, read, write  # noqa: E402
from fusion3d.draw import COLOURS  # noqa: E402
from fusion3d.store_scores import store  # noqa: E402
from fusion3d.train import load_model  # noqa: E402
from fusion3d.watch import ANGLES, CLEAR, PICTURES, fit_curve, remaining  # noqa: E402
from scripts.image_network import ready  # noqa: E402

LARGEST = 3.0  # degrees at the end of the slipping
NEAR = 16.0  # metres: up to this distance the heads of people are blurred
HEAD = 0.35  # metres: this part of a person, from the top, counts as the head


def load(drive: str, first: int, number: int) -> None:
    """Stores pictures first, first + 1, ... of a recording as the frames 0, 1, ... of a small data set."""
    day = drive[:10]
    texts = zipfile.ZipFile(io.BytesIO(read(f"{BUCKET}raw_data/{day}_calib.zip")))
    camera, lidar = (
        dict(line.split(": ", 1) for line in texts.read(f"{day}/{name}.txt").decode().splitlines() if ": " in line)
        for name in ("calib_cam_to_cam", "calib_velo_to_cam")
    )
    turn, shift = np.array(lidar["R"].split(), float).reshape(3, 3), np.array(lidar["T"].split(), float)
    lines = [f"P{k}: {camera[f'P_rect_0{k}']}" for k in range(4)] + [f"R0_rect: {camera['R_rect_00']}"]
    lines.append("Tr_velo_to_cam: " + " ".join(f"{v:.12e}" for v in np.column_stack([turn, shift]).ravel()))
    mapping = "\n".join(f"{day} {drive}_sync {first + i:010d}" for i in range(number))
    write(RAW / "devkit/mapping/train_mapping.txt", mapping.encode())
    write(RAW / "devkit/mapping/train_rand.txt", ",".join(str(i + 1) for i in range(number)).encode())
    for name in ("train", "val"):  # no picture of this folder belongs to a split
        write(RAW / f"{name}.txt", b"")
    for i in range(number):
        write(RAW / f"training/calib/{i:06d}.txt", "\n".join(lines).encode())
        write(RAW / f"training/label_2/{i:06d}.txt", b"")
    archive, folder = f"raw_data/{drive}/{drive}_sync.zip", f"{day}/{drive}_sync"
    missing = [i for i in range(number) if not (COMPACT / "images" / f"{i:06d}.jpg").exists()]
    kinds = (("velodyne_points", "velodyne", "bin"), ("image_02", "image_2", "png"))
    for start in range(0, len(missing), 8):
        group = missing[start : start + 8]
        for source, target, end in kinds:
            names = [f"{folder}/{source}/data/{first + i:010d}.{end}" for i in group]
            for i, (_, data) in zip(group, files(archive, names), strict=True):
                write(RAW / f"training/{target}/{i:06d}.{end}", data)
        for i in group:
            convert(i)
            for _, target, end in kinds:
                (RAW / f"training/{target}/{i:06d}.{end}").unlink()
        print(f"{start + len(group)} of {len(missing)} pictures loaded", flush=True)


def errors(number: int) -> np.ndarray:
    """Angle error of every picture: healthy at first, then slipping evenly, then staying at LARGEST."""
    return LARGEST * np.clip((np.arange(number) / number - 0.2) / 0.5, 0, 1)


def corrected(number: int, wrong: np.ndarray) -> list[tuple[float, bool]]:
    """What the check at run time makes of it: (angle that is left, sure enough to use the camera)."""
    curves, result = [fit_curve(i) for i in range(number)], []
    for i in range(number):
        window = range(max(0, i - PICTURES + 1), i + 1)  # in these pictures the camera stood a little differently
        summed = sum(np.interp(ANGLES + wrong[j] - wrong[i], ANGLES, curves[j]) for j in window)
        left, clear = remaining(summed, wrong[i])
        result.append((left, clear >= CLEAR))
    return result


def without_faces(frame: int) -> np.ndarray:
    """The picture of a frame with the heads of near people blurred. The heads are found with the LiDAR points that the
    image network takes for a person or a cyclist: everything up to HEAD below the highest such point around."""
    picture, points, calib = read_image(frame), read_points(frame), kitti.calibration(frame)
    person = CameraPainter()(frame, points)[:, 3:].sum(axis=1)
    pixel, depth = calib.to_pixel(points[:, :3])
    use = (person > 0.4) & (depth < NEAR) & (points[:, 2] < 0.6)  # the LiDAR stands 1.73 m above the street
    points, pixel, depth = points[use], pixel[use], depth[use]
    apart = np.linalg.norm(points[:, None, :2] - points[None, :, :2], axis=2)
    top = np.where(apart < 0.5, points[None, :, 2], -9.0).max(axis=1, initial=-9.0)
    mask = np.zeros(picture.shape[:2], dtype=np.uint8)
    for i in np.flatnonzero((points[:, 2] > top - HEAD) & (top > -0.9)):
        radius = max(3, round(0.14 * calib.projection[0, 0] / depth[i]))
        cv2.circle(mask, (int(pixel[i, 0]), int(pixel[i, 1])), radius, 255, -1)
    small = cv2.resize(picture, None, fx=1 / 16, fy=1 / 16, interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(cv2.resize(small, picture.shape[1::-1]), (0, 0), 6)
    share = cv2.GaussianBlur(mask, (0, 0), 3)[..., None] / 255.0
    return (picture * (1 - share) + blurred * share).astype(np.uint8)


def common_palette(picture: Image.Image) -> Image.Image:
    """116 colours of one picture and the colours of the boxes in four shades, which would get lost otherwise."""
    values = picture.quantize(116, method=Image.Quantize.MEDIANCUT).getpalette()[: 116 * 3]
    for colour in COLOURS.values():
        for share in (1.0, 0.75, 0.5, 0.3):
            values += [round(share * c + (1 - share) * 25) for c in colour]
    palette = Image.new("P", (1, 1))
    palette.putpalette(values)
    return palette


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drive", default="2011_09_29_drive_0071")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--number", type=int, default=120)
    parser.add_argument("--load-only", action="store_true")
    parser.add_argument("--every", type=int, default=2, help="shows every n-th picture")
    parser.add_argument("--width", type=int, default=960)
    args = parser.parse_args()
    if args.drive not in json.loads((RESULTS / "split.json").read_text())["test"]["names_of_the_drives"]:
        parser.error("the detectors have learned from this drive, choose one of the test split")
    if not args.load_only:
        ready()  # the image network is not part of the repository
    load(args.drive, args.first, args.number)
    if args.load_only:
        return
    store(list(range(args.number)), "clean")
    lidar, camera = load_model(WEIGHTS / "lidar_1.pt"), load_model(WEIGHTS / "fusion_1.pt")
    wrong = errors(args.number)
    left = corrected(args.number, wrong)
    show.read_image = without_faces  # only for drawing: the scores and the check are ready, the boxes use the points
    pictures = []
    for i in range(0, args.number, args.every):
        angle, sure = left[i]
        check = f"with check, off by {abs(angle):.1f} deg" if sure else "with check: not sure, camera off"
        columns = [
            show.column("LiDAR only", i, lidar, no_camera),
            show.column(
                f"LiDAR + camera, off by {wrong[i]:.1f} deg", i, camera, CameraPainter(mounting=Mounting(wrong[i]))
            ),
            show.column(check, i, camera, CameraPainter(mounting=Mounting(angle), off=not sure)),
        ]
        picture = np.concatenate(columns, axis=1)
        size = (args.width, round(picture.shape[0] * args.width / picture.shape[1]))
        pictures.append(Image.fromarray(cv2.resize(picture, size, interpolation=cv2.INTER_AREA)))
    palette = common_palette(pictures[len(pictures) // 2])
    small = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pictures]
    path = ROOT / "docs" / "demo.gif"
    small[0].save(path, save_all=True, append_images=small[1:], duration=100 * args.every, loop=0, optimize=True)
    print(path, f"{path.stat().st_size / 1e6:.1f} MB, {len(small)} pictures")


if __name__ == "__main__":
    main()
