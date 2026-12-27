"""Partial and complete download of KITTI files, tested without a network."""

import io
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from fusion3d import download
from fusion3d.front import POINT, direction, load_front

HEAD = 30  # bytes in front of the first point in the made-up archive


def sweep(rng: np.random.Generator, lasers: int = 64) -> np.ndarray:
    """A complete turn of a LiDAR: up to 2,000 points per laser, some lasers lose many of them."""
    rows = []
    for laser in range(lasers):
        turn = (np.arange(2000) + rng.random()) / 2000 * 2 * np.pi
        turn = turn[rng.random(2000) > rng.uniform(0, 0.3)]
        away = rng.uniform(5, 50, len(turn))
        rows.append(np.stack([away * np.cos(turn), away * np.sin(turn), np.full(len(turn), -laser / 20), turn], axis=1))
    return np.concatenate(rows).astype(np.float32)


def server(files: list[np.ndarray]) -> tuple[list[int], list[int], list[int]]:
    """The files behind each other as on the server: positions, numbers of points, and the bytes that were sent."""
    data, starts, sent = b"", [], []
    for f in files:
        starts.append(len(data) + HEAD)
        data += bytes(HEAD) + f.tobytes()

    def read(ranges: list[tuple[int, int]]) -> list[bytes]:
        sent.append(sum(last - first + 1 for first, last in ranges))
        return [data[first : last + 1] for first, last in ranges]

    return starts, [len(f) for f in files], sent, read


def test_the_front_part_holds_everything_the_camera_sees():
    files = [sweep(np.random.default_rng(seed)) for seed in range(6)]
    starts, numbers, sent, read = server(files)
    fronts = load_front(starts, numbers, read)
    assert sum(f is not None for f in fronts) >= 5
    assert sum(sent) < 0.45 * POINT * sum(numbers)
    for whole, front in zip(files, fronts, strict=True):
        if front is not None:
            seen = [p[np.minimum(direction(p), 1 - direction(p)) < 0.115] for p in (whole, front)]  # 41 degrees
            assert np.array_equal(*seen)


def test_a_file_that_is_different_has_to_be_loaded_completely():
    files = [sweep(np.random.default_rng(0), lasers=60), sweep(np.random.default_rng(1))[::-1].copy()]
    starts, numbers, _, read = server(files)
    assert load_front(starts, numbers, read) == [None, None]


def test_a_file_inside_a_remote_archive(monkeypatch):
    """The program reads the table of contents and then only the bytes of the wanted file."""
    archive, content = io.BytesIO(), {"a/one.bin": b"1" * 5000, "a/two.txt": bytes(range(256)) * 20}
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("a/one.bin", content["a/one.bin"], zipfile.ZIP_STORED)
        z.writestr("a/two.txt", content["a/two.txt"], zipfile.ZIP_DEFLATED)
    data = archive.getvalue()
    table = {
        i.filename: [i.header_offset, i.compress_size, i.CRC, i.compress_type]
        for i in zipfile.ZipFile(archive).infolist()
    }
    monkeypatch.setattr(download, "contents", lambda name: table)
    monkeypatch.setattr(download, "read_ranges", lambda url, ranges: [data[a : b + 1] for a, b in ranges])
    assert dict(download.files("x.zip", list(content))) == content
    table["a/one.bin"][2] += 1
    with pytest.raises(ValueError, match="checksum"):
        list(download.files("x.zip", ["a/one.bin"]))


def test_many_ranges_come_back_in_order_even_if_the_connection_breaks(monkeypatch):
    """A small server on this computer that drops the first request of every range."""
    data, seen = np.random.default_rng(0).bytes(50000), set()

    class Server(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            first, last = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
            if first not in seen:
                seen.add(first)
                self.close_connection = True
                return
            self.send_response(206)
            self.send_header("Content-Length", str(last - first + 1))
            self.end_headers()
            self.wfile.write(data[first : last + 1])

        def log_message(self, *args) -> None:
            pass

    monkeypatch.setattr(download.time, "sleep", lambda seconds: None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ranges = [(i, i + 99) for i in range(0, 5000, 100)]
    got = list(download.read_ranges(f"http://127.0.0.1:{server.server_port}/file", ranges, connections=4))
    server.shutdown()
    assert got == [data[a : b + 1] for a, b in ranges]


def test_the_oldest_picture_replaces_one_that_does_not_exist(monkeypatch, tmp_path):
    """At the start of a recording there is no picture from 0.3 seconds before."""
    pattern, asked = download.BEFORE[1], []
    there = {pattern.format(7, s): [0, 0, 0, 0] for s in (1, 2, 3)} | {pattern.format(9, 1): [0, 0, 0, 0]}
    picture = cv2.imencode(".png", np.zeros((4, 4, 3), dtype=np.uint8))[1].tobytes()
    monkeypatch.setattr(download, "COMPACT", tmp_path)
    monkeypatch.setattr(download, "contents", lambda archive: there)
    monkeypatch.setattr(download.kitti, "study_frames", lambda: [7, 9])
    monkeypatch.setattr(download, "files", lambda _, names: asked.extend(names) or [(n, picture) for n in names])
    download.before()
    assert asked == [pattern.format(*x) for x in ((7, 1), (7, 3), (9, 1), (9, 1))]
    stored = sorted(p.name for p in (tmp_path / "images_before").iterdir())
    assert stored == ["000007_01.jpg", "000007_03.jpg", "000009_01.jpg", "000009_03.jpg"]
