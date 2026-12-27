"""The KITTI metric on cases with known answers. The comparison with the official C++ program is in
scripts/check_metric.py; its result for the real detections is in results/metric_check.json."""

import numpy as np
import pytest

from fusion3d.kitti import Objects
from fusion3d.kitti_eval import count, evaluate, prepare, score_limits


def objects(rows: list[tuple]) -> Objects:
    """rows of (name, x, z, height in pixels, score) with optional occlusion and truncation."""
    rows = [(*r, 0, 0.0)[:7] if len(r) == 5 else (*r, 0.0)[:7] for r in rows]
    size = {
        "Car": (1.5, 1.6, 3.9),
        "Van": (1.5, 1.6, 3.9),
        "Pedestrian": (1.75, 0.6, 0.8),
        "Person_sitting": (1.2, 0.6, 0.8),
        "Cyclist": (1.75, 0.6, 1.75),
        "DontCare": (-1, -1, -1),
    }
    n = len(rows)
    left = np.array([100.0 + 10 * r[1] for r in rows])
    return Objects(
        np.array([r[0] for r in rows], dtype=object),
        np.array([r[6] for r in rows], dtype=float),
        np.array([r[5] for r in rows], dtype=int),
        np.zeros(n),
        np.array([[x, 100, x + 50, 100 + r[3]] for x, r in zip(left, rows, strict=True)], dtype=float).reshape(-1, 4),
        np.array([size[r[0]] for r in rows], dtype=float).reshape(-1, 3),
        np.array([[r[1], 1.7, r[2]] for r in rows], dtype=float).reshape(-1, 3),
        np.zeros(n),
        np.array([r[4] for r in rows], dtype=float),
    )


def many(n: int, **change) -> list[tuple]:
    """n cars far away from each other, with scores from 1 downwards."""
    return [
        ("Car", 10.0 * i + change.get("shift", 0), 20.0, change.get("height", 60), 1 - i / (2 * n)) for i in range(n)
    ]


def test_perfect_boxes_give_100_for_every_class():
    rows = [(name, 10.0 * i, 20.0, 60, 1.0) for name in ("Car", "Pedestrian", "Cyclist") for i in range(50)]
    truth = [objects([r]) for r in rows]
    result = evaluate(prepare(truth, truth), ("3d", "bev", "distance"))
    assert {v for metric in result.values() for c in metric.values() for v in c.values()} == {100.0}


def test_half_of_the_objects_found_gives_half_of_the_points():
    truth, found = objects(many(80)), objects(many(80)[:40])
    assert count(prepare([truth], [found]), "Car", 0).average_precision() == pytest.approx(50, abs=1.3)


def test_the_old_rule_uses_11_recall_points():
    """With half of the objects found, the recall steps 0, 0.1, ..., 0.5 count: 6 of 11."""
    truth, found = objects(many(80)), (objects(many(80)), objects(many(80)[:40]))
    counts = [count(prepare([truth], [f]), "Car", 0) for f in found]
    assert counts[0].average_precision(points=11) == pytest.approx(100)
    assert counts[1].average_precision(points=11) == pytest.approx(600 / 11, abs=1.3)


def test_false_alarms_with_high_scores_cost_more_than_those_with_low_scores():
    truth = objects(many(80))
    alarms = [("Car", 10.0 * i, 60.0, 60, 0.0) for i in range(80)]
    high = objects(many(80) + [(*a[:4], 2.0) for a in alarms])
    low = objects(many(80) + [(*a[:4], 0.1) for a in alarms])
    assert count(prepare([truth], [low]), "Car", 0).average_precision() == 100
    assert count(prepare([truth], [high]), "Car", 0).average_precision() == pytest.approx(50, abs=1)


def test_a_second_box_on_the_same_car_is_a_false_alarm():
    truth = objects(many(80))
    twice = objects(many(80) + [(*r[:4], r[4] - 0.001) for r in many(80, shift=0.1)])
    result = count(prepare([truth], [twice]), "Car", 0)
    assert result.right[0].max() == 80 and result.false[0].max() == 79  # the last copy is below the last limit
    assert result.average_precision() == pytest.approx(51.5, abs=1)  # right / (right + false) is 1, 2/3, 3/5, 4/7 ...


def test_vans_and_hard_cars_neither_help_nor_hurt():
    """The van has the size of a car here: the overlap must also be above 0.7 for a van to be ignored."""
    truth = objects(
        many(80) + [("Van", 0.0, 60.0, 60, 0), ("Car", 20.0, 60.0, 60, 0, 2), ("Car", 40.0, 60.0, 60, 0, 0, 0.4)]
    )
    found = objects(
        many(80) + [("Car", 0.0, 60.0, 60, 3.0), ("Car", 20.0, 60.0, 60, 3.0), ("Car", 40.0, 60.0, 60, 3.0)]
    )
    frames = prepare([truth], [found])
    assert count(frames, "Car", 0).average_precision() == 100
    assert count(frames, "Car", 0).total.sum() == 80 and count(frames, "Car", 2).total.sum() == 82


def test_small_detections_are_ignored():
    truth = objects(many(80))
    found = objects(many(80) + [("Car", 10.0 * i, 60.0, 30, 3.0) for i in range(80)])
    frames = prepare([truth], [found])
    assert count(frames, "Car", 0).average_precision() == 100  # easy: less than 40 pixels high
    assert count(frames, "Car", 1).average_precision() < 60  # moderate: high enough to count


def test_dontcare_regions_only_matter_for_the_distance_metric():
    truth = objects(many(80) + [("DontCare", 500.0, 60.0, 60, 0)])
    found = objects(many(80) + [("Car", 500.0, 60.0, 60, 3.0)])
    frames = prepare([truth], [found])
    assert count(frames, "Car", 0, "3d").false.max() == 1
    assert count(frames, "Car", 0, "distance").false.max() == 0


def test_the_limit_of_the_overlap_is_strict():
    """A car box that is moved along its length by d overlaps by (3.9 - d) / (3.9 + d): 0.7 at d = 0.688 m."""
    truth = objects(many(80))
    for move, result in ((0.68, 100), (0.70, 0)):
        assert count(prepare([truth], [objects(many(80, shift=move))]), "Car", 0).average_precision() == result
    assert count(prepare([truth], [objects(many(80, shift=0.9))]), "Car", 0, "distance", 1.0).average_precision() == 100
    assert count(prepare([truth], [objects(many(80, shift=1.1))]), "Car", 0, "distance", 1.0).average_precision() == 0


def test_reach_ignores_objects_that_are_nearer_or_farther():
    truth, found = objects(many(80)), objects(many(80)[40:])
    frames = prepare([truth], [found])
    assert count(frames, "Car", 0, reach=(0, 400)).average_precision() == 0
    assert count(frames, "Car", 0, reach=(405, 2000)).average_precision() > 90


def test_with_few_objects_the_official_rule_stops_early():
    """A trap: every score limit belongs to one found object, so 14 objects give at most 14 of 40 steps."""
    assert len(score_limits(np.linspace(0, 1, 14), 14)) == 14
    truth = objects(many(14))
    assert count(prepare([truth], [truth]), "Car", 0).average_precision() == pytest.approx(100 * 13 / 40)


def test_empty_frames():
    empty = objects([])
    frames = prepare([empty, objects(many(3))], [objects(many(2)), empty])
    assert count(frames, "Car", 0).average_precision() == 0
    assert count(prepare([empty], [empty]), "Car", 0).average_precision() == 0
