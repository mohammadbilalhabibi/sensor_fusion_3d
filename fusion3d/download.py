"""Downloads only the parts of KITTI that this project needs; the complete archives have 79 GB.

    python -m fusion3d.download small                 labels, calibration, development kit, split lists (33 MB)
    python -m fusion3d.download frames                LiDAR and camera of all 7,481 labelled frames (20.5 GB)
    python -m fusion3d.download frames --limit 100    a random sample of them, to try things out (0.3 GB)
    python -m fusion3d.download frames --front-only   only the part of the LiDAR files that the camera sees (12 GB)
    python -m fusion3d.download before                pictures taken 100 and 300 ms before the frames (2.1 GB)

Source: https://registry.opendata.aws/kitti/, a public bucket that needs no account. Licence of the
data: CC BY-NC-SA 3.0. The archives are zip files, so one HTTP range request returns exactly one of
the files inside. Every complete file is checked with the CRC-32 from the table of contents of its
archive; how a part of a LiDAR file is checked is written in front.py. An interrupted download
continues where it stopped.
"""

import argparse
import http.client
import io
import json
import random
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import kitti
from .config import COMPACT, RAW
from .convert import JPEG
from .front import POINT, load_front

BUCKET = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
LISTS = "https://raw.githubusercontent.com/open-mmlab/OpenPCDet/master/data/kitti/ImageSets/"
SMALL = ("data_object_label_2.zip", "data_object_calib.zip", "devkit_object.zip")
FRAMES = {
    "data_object_velodyne.zip": "training/velodyne/{:06d}.bin",
    "data_object_image_2.zip": "training/image_2/{:06d}.png",
}
BEFORE = ("data_object_prev_2.zip", "training/prev_2/{:06d}_{:02d}.png")
SLACK = 128  # the header in front of a file may be a little longer than the table says
LIDAR_HEADER = 86  # length of this header for all LiDAR files


def read(url: str, first: int | None = None, last: int | None = None) -> bytes:
    """The bytes first..last of a file on the server, or all of it; tries again if the connection breaks."""
    headers = {} if first is None else {"Range": f"bytes={first}-{last}"}
    for attempt in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as answer:
                return answer.read()
        except urllib.error.HTTPError as error:
            if error.code < 500:
                raise
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(2**attempt)
    raise SystemExit(f"no connection to {url}")


def read_ranges(url: str, ranges: list[tuple[int, int]], connections: int = 8) -> Iterator[bytes]:
    """The bytes of many ranges, in their order. Several workers, each of them keeps its connection open."""
    where, own = urllib.parse.urlsplit(url), threading.local()
    connect = http.client.HTTPSConnection if where.scheme == "https" else http.client.HTTPConnection

    def one(span: tuple[int, int]) -> bytes:
        for attempt in range(8):
            if not hasattr(own, "link"):
                own.link = connect(where.netloc, timeout=60)
            try:
                own.link.request("GET", where.path, headers={"Range": f"bytes={span[0]}-{span[1]}"})
                answer = own.link.getresponse()
                data = answer.read()
                if answer.status == 206:
                    return data
                if answer.status < 500:
                    raise SystemExit(f"{url}: the server answers {answer.status}")
            except (OSError, http.client.HTTPException):
                own.link.close()  # the next request opens a new connection
            time.sleep(min(2**attempt, 30))
        raise SystemExit(f"no connection to {url}")

    with ThreadPoolExecutor(connections) as pool:
        yield from pool.map(one, ranges)


class RemoteFile(io.RawIOBase):
    """A file on the server that can be read like a local one; used for the tables of contents."""

    def __init__(self, url: str) -> None:
        self.url, self.at = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as answer:
            self.size = int(answer.headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def read(self, n: int = -1) -> bytes:
        end = self.size if n is None or n < 0 else min(self.size, self.at + n)
        data = read(self.url, self.at, end - 1) if end > self.at else b""
        self.at += len(data)
        return data


def contents(archive: str) -> dict[str, list[int]]:
    """Name of every file in an archive -> [position, stored size, CRC-32, compression]; kept on the disk."""
    note = RAW / "contents" / f"{Path(archive).stem}.json"
    if not note.exists():
        files = zipfile.ZipFile(RemoteFile(BUCKET + archive)).infolist()
        table = {
            f.filename: [f.header_offset, f.compress_size, f.CRC, f.compress_type] for f in files if not f.is_dir()
        }
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_text(json.dumps(table), encoding="utf-8")
    return json.loads(note.read_text(encoding="utf-8"))


def unpack(data: bytes, size: int, checksum: int, compression: int) -> bytes:
    """The file inside a piece of a zip archive that starts with the header of this file."""
    if data[:4] != b"PK\x03\x04":
        raise ValueError("this is not the start of a file in a zip archive")
    begin = 30 + sum(struct.unpack("<HH", data[26:30]))
    body = data[begin : begin + size]
    body = zlib.decompress(body, -15) if compression == zipfile.ZIP_DEFLATED else body
    if zlib.crc32(body) != checksum:
        raise ValueError("wrong checksum")
    return body


def files(archive: str, names: list[str]) -> Iterator[tuple[str, bytes]]:
    """Some files of an archive on the server, one after the other."""
    table = contents(archive)
    ranges = [(table[n][0], table[n][0] + 30 + len(n) + SLACK + table[n][1]) for n in names]
    for name, data in zip(names, read_ranges(BUCKET + archive, ranges), strict=True):
        yield name, unpack(data, *table[name][1:])


def fronts(archive: str, names: list[str]) -> Iterator[tuple[str, bytes]]:
    """The front parts of LiDAR files. A file that has to be loaded completely is left out."""
    table = contents(archive)
    starts, numbers = [table[n][0] + LIDAR_HEADER for n in names], [table[n][1] // POINT for n in names]
    parts = load_front(starts, numbers, lambda ranges: read_ranges(BUCKET + archive, ranges, 32))
    for name, points in zip(names, parts, strict=True):
        if points is not None:
            yield name, points.tobytes()


def write(path: Path, data: bytes) -> None:
    """Never leaves a half-written file under the final name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(path.name + ".part")
    draft.write_bytes(data)
    draft.replace(path)


def groups(items: list, size: int = 8) -> Iterable[list]:
    return (items[i : i + size] for i in range(0, len(items), size))


def small() -> None:
    for name in ("train.txt", "val.txt"):
        write(RAW / name, read(LISTS + name))
    for name in SMALL:
        zipfile.ZipFile(io.BytesIO(read(BUCKET + name))).extractall(RAW / ("devkit" if "devkit" in name else "."))
        print("unpacked", name, flush=True)


def frames(limit: int | None, front_only: bool) -> None:
    order = kitti.official_list("train") + kitti.official_list("val")
    random.Random(0).shuffle(order)
    order = [f for f in order[:limit] if not (COMPACT / "images" / f"{f:06d}.jpg").exists()]
    for n, group in enumerate(groups(order), start=1):
        for archive, pattern in FRAMES.items():
            ways = [fronts, files] if front_only and pattern.endswith(".bin") else [files]
            for way in ways:
                missing = [pattern.format(f) for f in group if not (RAW / pattern.format(f)).exists()]
                if not missing:
                    continue
                for name, data in way(archive, missing):
                    write(RAW / name, data)
        print(f"{time.strftime('%H:%M')} {min(8 * n, len(order))} of {len(order)} frames", flush=True)


def before(limit: int | None = None) -> None:
    """The pictures 0.1 and 0.3 s before the frames of the failure study. Five of the 1,257 frames are the first or
    second picture of their recording; for them the oldest picture that exists takes the place of the one from 0.3 s."""
    archive, pattern = BEFORE
    folder, table = COMPACT / "images_before", contents(archive)
    folder.mkdir(parents=True, exist_ok=True)
    wanted = [(f, steps) for f in kitti.study_frames() for steps in (1, 3)]
    wanted = [(f, steps) for f, steps in wanted if not (folder / f"{f:06d}_{steps:02d}.jpg").exists()][:limit]
    for n, group in enumerate(groups(wanted), start=1):
        names = [next(x for s in range(steps, 0, -1) if (x := pattern.format(f, s)) in table) for f, steps in group]
        for (f, steps), (_, data) in zip(group, files(archive, names), strict=True):
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            write(folder / f"{f:06d}_{steps:02d}.jpg", cv2.imencode(".jpg", image, JPEG)[1].tobytes())
        if n % 10 == 0:
            print(f"{time.strftime('%H:%M')} {min(8 * n, len(wanted))} of {len(wanted)} pictures", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("small", "frames", "before"))
    parser.add_argument("--limit", type=int, help="number of frames or pictures")
    parser.add_argument("--front-only", action="store_true", help="load only the front part of the LiDAR files")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    {"small": small, "frames": lambda: frames(args.limit, args.front_only), "before": lambda: before(args.limit)}[
        args.part
    ]()


if __name__ == "__main__":
    main()
