"""How sure is a difference between two detectors? A paired bootstrap over blocks of 10 seconds.

Pictures taken within a few seconds show the same street and the same people, so they are not
independent measurements. Therefore the recordings are cut into blocks of 10 seconds. Whole blocks
are drawn with replacement, as many as there are, both detectors are measured on the same draw, and
this is repeated 2,000 times.

Whole drives instead of blocks would be the more careful choice, but half of all pedestrians of the
test split are in one single drive. Both intervals are reported.
"""

from dataclasses import dataclass

import numpy as np

from . import kitti
from .kitti_eval import STEPS, Frame, count

DRAWS = 2000
BLOCK = 100  # pictures, 10 per second


def blocks(frames: list[int]) -> list[str]:
    """The name of the block of every frame: drive and number of the block inside the drive."""
    return [f"{drive}/{picture // BLOCK:02d}" for drive, picture in map(kitti.drives().get, frames)]


@dataclass
class UnitCounts:
    """Right detections and false alarms of every unit (block or drive) at a fine grid of score limits."""

    names: list[str]
    right: np.ndarray  # (units, limits)
    false: np.ndarray  # (units, limits)
    total: np.ndarray  # (units,) labels that should be found

    def by_drive(self) -> "UnitCounts":
        """The same counts for whole drives."""
        return _collect([n.split("/")[0] for n in self.names], self.right, self.false, self.total)

    def only(self, drive: str) -> "UnitCounts":
        """The blocks of one drive."""
        use = np.array([n.split("/")[0] == drive for n in self.names])
        return UnitCounts([n for n, u in zip(self.names, use, strict=True) if u], *(self._rows(use)))

    def _rows(self, use: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.right[use], self.false[use], self.total[use]

    def average_precision(self, draws: np.ndarray) -> np.ndarray:
        """AP in percent for every draw; draws (d, units) says how often each unit was drawn.

        As in the official rule, the last recall step counts even if it is not reached completely."""
        right, false, total = draws @ self.right, draws @ self.false, draws @ self.total
        recall = right / np.maximum(total, 1)[:, None]
        precision, highest = right / np.maximum(right + false, 1), recall.max(axis=1)
        result = np.zeros(len(draws))
        for step in range(1, STEPS + 1):
            needed = np.minimum(step / STEPS, highest)
            best = np.where(recall >= needed[:, None] - 1e-9, precision, 0).max(axis=1)
            result += np.where((step - 1) / STEPS <= highest - 0.5 / np.maximum(total, 1), best, 0)
        return 100 * result / STEPS


def _collect(units: list[str], right: np.ndarray, false: np.ndarray, total: np.ndarray) -> UnitCounts:
    """Adds up the rows that belong to the same unit; units in alphabetical order."""
    names, row = np.unique(units, return_inverse=True)
    sums = [np.zeros((len(names), *a.shape[1:]), dtype=int) for a in (right, false, total)]
    for into, values in zip(sums, (right, false, total), strict=True):
        np.add.at(into, row, values)
    return UnitCounts(names.tolist(), *sums)


def count_by_unit(
    frames: list[Frame],
    units: list[str],
    name: str,
    level: int = 1,
    metric: str = "3d",
    metres: float = 2.0,
    limits: int = 400,
) -> UnitCounts:
    """units: the unit of every frame, for example from blocks()."""
    counts = count(frames, name, level, metric, metres, limits=limits)
    return _collect(units, counts.right, counts.false, counts.total)


def draw(units: int, seed: int = 0) -> np.ndarray:
    """(DRAWS + 1, units): how often each unit is used. The first row uses every unit once."""
    drawn = np.random.default_rng(seed).multinomial(units, np.full(units, 1 / units), DRAWS)
    return np.concatenate([np.ones((1, units), dtype=int), drawn])


def interval(values: np.ndarray, share: float = 0.95) -> list[float]:
    """The middle 95 % of the values."""
    low, high = np.nanquantile(values, [(1 - share) / 2, (1 + share) / 2])
    return [round(float(low), 2), round(float(high), 2)]


def never_rising(gain: np.ndarray) -> np.ndarray:
    """The rows of gain (d, errors) that never rise and are closest to the measured ones (least squares).

    A camera that is turned further cannot help more, so a rise is noise. A run of values that rise
    is replaced by its mean (isotonic regression, written with the formula max over ends of min over starts)."""
    n, total = gain.shape[1], np.cumsum(np.pad(gain, ((0, 0), (1, 0))), axis=1)
    fitted = np.empty_like(gain, dtype=float)
    for i in range(n):
        means = np.stack(
            [[(total[:, b + 1] - total[:, a]) / (b + 1 - a) for a in range(i + 1)] for b in range(i, n)]
        )  # (ends, starts, d)
        fitted[:, i] = means.min(axis=1).max(axis=0)
    return fitted


def break_even(errors: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Size of the error at which the gain of the camera is used up, for every row of gain (d, errors).

    errors rise from 0. The answer is where the smoothed gain, see never_rising(), reaches zero, on the
    straight line between two measured errors: 0 if the camera does not help even without an error,
    infinity if it still helps at the largest error.
    """
    gain = never_rising(gain)
    result = np.where(gain[:, 0] <= 1e-9, 0.0, np.inf)
    for i in range(1, len(errors)):
        before, after = gain[:, i - 1], gain[:, i]
        crossing = (before > 1e-9) & (after <= 1e-9)
        share = np.minimum(before / np.where(crossing, before - after, 1), 1)
        result = np.where(crossing, errors[i - 1] + share * (errors[i] - errors[i - 1]), result)
    return result


def harm_from(errors: np.ndarray, gain: np.ndarray) -> float | None:
    """The smallest measured error from which on the whole interval of the gain lies below zero.
    gain (d, errors): row 0 the measurement, the other rows the draws."""
    below = np.array([interval(gain[1:, i])[1] < 0 for i in range(len(errors))])
    for i in range(len(errors)):
        if below[i:].all():
            return float(errors[i])
    return None
