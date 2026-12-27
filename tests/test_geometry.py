import numpy as np
import pytest
from shapely.geometry import Polygon

from fusion3d.geometry import box_corners, common_area, iou_matrix, paired_iou, points_in_box, suppress, wrap


def boxes(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [
            rng.uniform(-2, 2, (n, 2)),
            rng.uniform(-1, 1, n),
            rng.uniform(0.5, 5, n),
            rng.uniform(0.5, 2, n),
            rng.uniform(1, 2, n),
            rng.uniform(-np.pi, np.pi, n),
        ]
    )


def test_shared_area_agrees_with_a_polygon_library():
    a, b = boxes(300, 1), boxes(300, 2)
    flat = [0, 1, 3, 4, 6]
    expected = [
        Polygon(p[:4, :2]).intersection(Polygon(q[:4, :2])).area
        for p, q in zip(box_corners(a), box_corners(b), strict=True)
    ]
    assert np.allclose(common_area(a[:, flat], b[:, flat]), expected, atol=1e-9)
    assert max(expected) > 1


def test_known_overlaps():
    box = np.array([[10.0, 3.0, 0.0, 4.0, 2.0, 1.5, 0.7]])
    assert np.allclose(paired_iou(box, box), 1)
    turned = box + [0, 0, 0, 0, 0, 0, np.pi]  # front and back exchanged: the same space
    assert np.allclose(paired_iou(box, turned), 1)
    above = box + [0, 0, 0.75, 0, 0, 0, 0]  # half a height higher
    assert np.allclose(np.ravel(paired_iou(box, above)), [1, 1 / 3])
    square = np.array([[0, 0, 0, 1, 1, 1, 0.0]])  # a square and itself turned by 45 degrees: an octagon
    octagon = 2 * (np.sqrt(2) - 1)
    assert np.isclose(paired_iou(square, square + [0, 0, 0, 0, 0, 0, np.pi / 4])[0][0], octagon / (2 - octagon))


def test_matrix_and_pairs_agree():
    a, b = boxes(12, 3) + [5, 0, 0, 0, 0, 0, 0], boxes(9, 4) + [5, 0, 0, 0, 0, 0, 0]
    above, full = iou_matrix(a, b)
    for i in range(12):
        for j in range(9):
            assert np.allclose([above[i, j], full[i, j]], np.ravel(paired_iou(a[i : i + 1], b[j : j + 1])))


def test_points_in_box():
    box = np.array([10.0, 0.0, 0.0, 4.0, 2.0, 2.0, np.pi / 2])  # 4 m along y
    points = np.array([[10, 1.9, 0], [11.9, 0, 0], [10, 0, 0.99], [10, 0, 1.01], [10.99, -1.99, -0.99]])
    assert points_in_box(points, box).tolist() == [True, False, True, False, True]
    assert points_in_box(points, box, margin=1).tolist() == [True, True, True, True, True]


def test_suppression_keeps_the_best_and_the_far_ones():
    a = np.array([[0, 0, 0, 4, 2, 1, 0], [0.3, 0, 0, 4, 2, 1, 0], [20, 0, 0, 4, 2, 1, 0]], dtype=float)
    assert suppress(a, np.array([0.5, 0.9, 0.1]), 0.5).tolist() == [1, 2]
    assert suppress(np.zeros((0, 7)), np.zeros(0), 0.5).tolist() == []


@pytest.mark.parametrize("angle", [-7.0, -np.pi, 0.0, 3.0, 9.0])
def test_wrap(angle):
    assert -np.pi <= wrap(angle) <= np.pi
    assert np.isclose(np.exp(1j * wrap(angle)), np.exp(1j * angle))
