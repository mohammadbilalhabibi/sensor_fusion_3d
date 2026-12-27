"""Loads only the front part of LiDAR files: 0.7 instead of 1.9 MB each, for slow connections.

A KITTI sweep is stored laser by laser, and every laser begins and ends its turn straight ahead. So
all points that the camera can see stand in 64 short pieces around the borders between two lasers.
The file does not say where the borders are, but 128 single points, spread evenly over the file,
tell how often the lasers have turned up to there.

The result is a shorter file in the original format, and the converter makes exactly the same of it
as of the complete file. A checksum is not possible for a part of a file. Instead every piece must
reach far enough to both sides and there must be 64 lasers; otherwise the answer is None, and the
complete file has to be loaded.
"""

from collections.abc import Callable, Generator, Iterable

import numpy as np

from .convert import beam_numbers

LASERS, PROBES = 64, 128
POINT = 16  # bytes: x, y, z, reflectivity
NEEDED = 0.122  # to each side, as a share of a full turn (44 degrees; the camera sees 41)
PER_TURN = 2100  # points of one laser in one turn if nothing is lost
SPARE = 60  # more points at both ends of a piece, because the borders are not known exactly

Ranges = list[tuple[int, int]]  # first and last byte


def direction(points: np.ndarray) -> np.ndarray:
    """0 = straight ahead, then counter-clockwise up to 1."""
    return np.mod(np.arctan2(points[:, 1], points[:, 0]) / (2 * np.pi), 1)


def borders(spots: np.ndarray, seen: np.ndarray, number: int) -> np.ndarray | None:
    """Where the lasers begin (65 positions, the last one is the end), estimated from the directions
    `seen` at the positions `spots` in a file with `number` points."""
    turns = [0.0]
    for step, share in zip(np.diff(spots, prepend=0), seen, strict=True):
        guess = turns[-1] + LASERS * step / number
        turns.append(share + np.round(guess - share))  # the full number of turns that fits best
    turns.append(LASERS)
    if np.any(np.diff(turns) <= 0):
        return None
    return np.interp(np.arange(LASERS + 1), turns, np.concatenate([[0], spots, [number]])).astype(int)


def missing(piece: np.ndarray, left: bool, right: bool) -> tuple[int, int]:
    """How many points before and after a piece are still needed to see far enough to both sides."""
    begin, end = direction(piece[[0, -1]])
    before = begin - (1 - NEEDED) if begin > 0.5 else begin + NEEDED
    after = NEEDED - end if end < 0.5 else 1 - end + NEEDED
    return tuple(int(x * PER_TURN) + 30 if x > 0 and wanted else 0 for x, wanted in ((before, left), (after, right)))


def load_front(
    starts: list[int], numbers: list[int], read: Callable[[Ranges], Iterable[bytes]]
) -> list[np.ndarray | None]:
    """Front parts (n, 4) of several files. starts: position of the first point of every file on the
    server; numbers: how many points it has; read: gives the bytes of some ranges."""
    work = steps(starts, numbers)
    try:
        ranges = next(work)
        while True:
            ranges = work.send(list(read(ranges)))
    except StopIteration as end:
        return end.value


def steps(starts: list[int], numbers: list[int]) -> Generator[Ranges, list[bytes], list[np.ndarray | None]]:
    """The work of load_front: asks for ranges with `yield` and gets their bytes back. So the requests
    of several groups of files can be sent together."""

    def places(wanted: list[tuple[int, int, int]]) -> Ranges:
        return [(starts[f] + POINT * a, starts[f] + POINT * b - 1) for f, a, b in wanted]

    def points(data: list[bytes]) -> list[np.ndarray]:
        return [np.frombuffer(b, dtype=np.float32).reshape(-1, 4) for b in data]

    spots = [((np.arange(PROBES) + 0.5) / PROBES * n).astype(int) for n in numbers]
    seen = points((yield places([(f, s, s + 1) for f in range(len(starts)) for s in spots[f].tolist()])))
    seen = direction(np.concatenate(seen)).reshape(-1, PROBES)
    reach, wanted = int(NEEDED * PER_TURN) + SPARE, []
    for f, n in enumerate(numbers):
        at = borders(spots[f], seen[f], n)
        if at is not None:
            wanted += [(f, max(int(b) - reach, 0), min(int(b) + reach, n)) for b in at]
    pieces = dict(zip(wanted, points((yield places(wanted))), strict=True))

    for _ in range(4):  # some pieces are too short, because the estimate of the border was wrong
        more = {}
        for (f, a, b), piece in pieces.items():
            left, right = missing(piece, a > 0, b < numbers[f])
            if left or right:
                more[f, a, b] = [(f, max(a - left, 0), a), (f, b, min(b + right, numbers[f]))]
        if not more:
            break
        extra = iter(points((yield places([p for pair in more.values() for p in pair if p[1] < p[2]]))))
        for key, (before, after) in more.items():
            joined = pieces.pop(key)
            joined = np.concatenate([next(extra), joined]) if before[1] < before[2] else joined
            joined = np.concatenate([joined, next(extra)]) if after[1] < after[2] else joined
            pieces[key[0], before[1], after[2]] = joined

    return [_join({k[1:]: p for k, p in pieces.items() if k[0] == f}, n) for f, n in enumerate(numbers)]


def _join(pieces: dict[tuple[int, int], np.ndarray], number: int) -> np.ndarray | None:
    """The pieces of one file behind each other, if everything is as expected."""
    places = sorted(pieces)
    apart = all(a[1] <= b[0] for a, b in zip(places[:-1], places[1:], strict=True))
    if len(places) != LASERS + 1 or not apart:
        return None
    if any(missing(pieces[a, b], a > 0, b < number) != (0, 0) for a, b in places):
        return None
    joined = np.concatenate([pieces[p] for p in places])
    return joined if beam_numbers(joined).max() == LASERS - 1 else None
