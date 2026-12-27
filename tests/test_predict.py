"""The prediction from image scores, on made-up pictures whose scores are exactly right."""

import numpy as np
import pytest

from fusion3d import kitti, predict
from fusion3d.camera import CELLS, KINDS
from fusion3d.config import SCORES


@pytest.fixture(scope="module")
def perfect_scores(world) -> list[int]:
    """For every frame a map that says "person" exactly where a pedestrian is in the picture, and so on."""
    folder = SCORES / "clean"
    folder.mkdir(parents=True, exist_ok=True)
    for frame in world:
        scores, objects = np.zeros((len(KINDS), *CELLS), dtype=np.uint8), kitti.labels(frame)
        for name, kind in (("Car", 1), ("Pedestrian", 3), ("Cyclist", 4)):
            for left, top, right, bottom in objects.box2d[objects.name == name]:
                x, y = np.array([left, right]) / 1242 * CELLS[1], np.array([top, bottom]) / 375 * CELLS[0]
                scores[kind, int(y[0]) : int(y[1]) + 1, int(x[0]) : int(x[1]) + 1] = 255
        np.save(folder / f"{frame:06d}.npy", scores)
    return world


def test_a_person_loses_its_score_after_about_half_its_width(perfect_scores):
    found = predict.collect(perfect_scores)
    people, cars = predict.summary(found["Pedestrian"]), predict.summary(found["Car"])
    assert (
        people["objects"] >= 8 and people["score"][len(predict.ANGLES) // 2] > 0.9 and abs(people["best_angle"]) <= 0.5
    )
    away, width = np.mean(found["Pedestrian"].away), 0.8
    assert people["break_even"] == pytest.approx(np.degrees(width / 2 / away), abs=0.6)
    assert cars["break_even"] is None or cars["break_even"] > 1.5 * people["break_even"]


def test_the_half_angle_is_found_between_two_measured_angles():
    curve = np.clip(1 - np.abs(predict.ANGLES) / 4, 0, None)  # half of the score is left at 2 degrees
    assert predict.half_angle(curve) == pytest.approx(2.0, abs=0.01)
    assert predict.half_angle(np.ones(len(predict.ANGLES))) is None
