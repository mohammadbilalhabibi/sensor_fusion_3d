"""Turns raw KITTI frames into small files with only what this project needs.

    python -m fusion3d.convert [--delete-raw] [--watch]

A LiDAR sweep shrinks from 1.9 MB to about 0.2 MB: points that the camera cannot see (no labels
there) or that are far outside the grid are dropped, positions are stored in steps of 2 mm. The
image becomes a JPEG. Every frame is read back and compared before the raw files may be deleted.
"""

import argparse
import time

import cv2
import numpy as np

from .config import COMPACT, RAW
from .kitti import Calibration, calibration

STEP = 0.002  # metres per count of the stored integers
KEEP = np.array([[0.0, 60.0], [-40.0, 40.0], [-4.0, 3.0]])
JPEG = [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]


def beam_numbers(points: np.ndarray) -> np.ndarray:
    """Number of the laser (0 = highest, 63 = lowest) that measured each point of a complete sweep.

    KITTI does not store it, but the file holds one laser after the other, each turning once
    counter-clockwise from the driving direction. A new laser starts where the direction jumps
    from the last quarter of the circle back to the first one.
    """
    quarter = np.floor(np.mod(np.arctan2(points[:, 1], points[:, 0]), 2 * np.pi) / (np.pi / 2)).astype(int)
    starts = (quarter[1:] == 0) & (quarter[:-1] == 3)
    return np.concatenate([[0], np.cumsum(starts)])


def compact_points(raw: np.ndarray, calib: Calibration, image_size: tuple[int, int]) -> np.ndarray:
    """int16 (n, 5): x, y, z in steps of 2 mm, reflectivity 0-255, laser number; only visible points."""
    pixel, depth = calib.to_pixel(raw[:, :3])
    keep = (depth > 0) & np.all((pixel >= 0) & (pixel < image_size), axis=1)
    keep &= np.all((raw[:, :3] >= KEEP[:, 0]) & (raw[:, :3] <= KEEP[:, 1]), axis=1)
    beam = beam_numbers(raw)
    return np.column_stack([np.round(raw[keep, :3] / STEP), np.round(raw[keep, 3] * 255), beam[keep]]).astype(np.int16)


def read_points(frame: int) -> np.ndarray:
    """float32 (n, 5): x, y, z in metres, reflectivity 0-1, laser number."""
    points = np.load(COMPACT / "points" / f"{frame:06d}.npy").astype(np.float32)
    points[:, :3] *= STEP
    points[:, 3] /= 255
    return points


def read_image(frame: int) -> np.ndarray:
    """The colour image, uint8 (height, width, 3), red first."""
    return cv2.imread(str(COMPACT / "images" / f"{frame:06d}.jpg"), cv2.IMREAD_COLOR)[..., ::-1]


def convert(frame: int) -> None:
    """Writes the small files of one frame and proves that they agree with the originals."""
    name = f"{frame:06d}"
    raw = np.fromfile(RAW / "training" / "velodyne" / f"{name}.bin", dtype=np.float32).reshape(-1, 4)
    image = cv2.imread(str(RAW / "training" / "image_2" / f"{name}.png"), cv2.IMREAD_COLOR)
    size = (image.shape[1], image.shape[0])
    points = compact_points(raw, calibration(frame), size)
    for folder in ("points", "images"):
        (COMPACT / folder).mkdir(parents=True, exist_ok=True)
    draft = COMPACT / "points" / f"{name}.tmp.npy"
    np.save(draft, points)
    draft.replace(COMPACT / "points" / f"{name}.npy")
    draft = COMPACT / "images" / f"{name}.tmp.jpg"
    cv2.imwrite(str(draft), image, JPEG)
    draft.replace(COMPACT / "images" / f"{name}.jpg")

    try:
        compare(frame, raw, image)
    except ValueError:  # never leave a file behind that does not agree with the original
        for path in (COMPACT / "points" / f"{name}.npy", COMPACT / "images" / f"{name}.jpg"):
            path.unlink()
        raise
    beams = int(beam_numbers(raw).max()) + 1
    if beams != 64:  # in a few original files the lowest lasers are missing, for example in frame 3942
        print(f"frame {name} has {beams} instead of 64 lasers", flush=True)


def compare(frame: int, raw: np.ndarray, image: np.ndarray) -> None:
    """Raises ValueError if the stored files of a frame differ from the original points and picture."""
    size = (image.shape[1], image.shape[0])
    stored, picture = read_points(frame), read_image(frame)[..., ::-1]
    nearest = np.abs(stored[:, None, :3] - raw[None, ::997, :3]).max(axis=2).min(axis=0)  # a sample of raw points ...
    pixel, depth = calibration(frame).to_pixel(raw[::997, :3])
    inside = (depth > 0) & np.all((pixel >= 0) & (pixel < size), axis=1)
    inside &= np.all((raw[::997, :3] >= KEEP[:, 0]) & (raw[::997, :3] <= KEEP[:, 1]), axis=1)
    if np.any(nearest[inside] > STEP):  # ... must be there again
        raise ValueError(f"frame {frame:06d}: the stored points do not match the original")
    if picture.shape != image.shape or cv2.absdiff(picture, image).mean() > 4:
        raise ValueError(f"frame {frame:06d}: the stored image does not match the original")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--delete-raw", action="store_true", help="delete the raw files of converted frames")
    parser.add_argument("--watch", action="store_true", help="keep running while the download goes on")
    args = parser.parse_args()
    listed = RAW / "converted.txt"
    done, count = set(listed.read_text().split()) if listed.exists() else set(), 0
    failed: set[str] = set()
    while True:
        clouds = {p.stem for p in (RAW / "training" / "velodyne").glob("*.bin")}
        ready = sorted((clouds & {p.stem for p in (RAW / "training" / "image_2").glob("*.png")}) - done - failed)
        for name in ready:
            try:
                convert(int(name))
            except ValueError as error:  # go on with the next frame, keep the raw files of this one
                print(error, flush=True)
                failed.add(name)
                continue
            with listed.open("a") as f:
                f.write(name + "\n")
            done.add(name)
            count += 1
            if args.delete_raw:
                (RAW / "training" / "velodyne" / f"{name}.bin").unlink()
                (RAW / "training" / "image_2" / f"{name}.png").unlink()
        if ready:
            print(f"{time.strftime('%H:%M')} {len(ready)} more frames converted, {len(done)} in total", flush=True)
        if not args.watch or len(done | failed) >= 7481:
            break
        time.sleep(30)
    print(f"finished: {count} frames converted, {len(done)} in total, failed: {sorted(failed) or 'none'}")


if __name__ == "__main__":
    main()
