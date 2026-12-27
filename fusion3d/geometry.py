"""Rotated boxes: corners, points inside, overlap (IoU) and non-maximum suppression.

A box is a row (x, y, z, length, width, height, yaw) in the LiDAR frame: (x, y, z) is the centre,
yaw is counted counter-clockwise from the x axis (forward) towards the y axis (left).
"""

import numpy as np

# Corner i of a box in units of half length, half width, half height; 0-3 bottom, 4-7 top.
_SIGNS = np.array(
    [[1, 1, -1], [-1, 1, -1], [-1, -1, -1], [1, -1, -1], [1, 1, 1], [-1, 1, 1], [-1, -1, 1], [1, -1, 1]], dtype=float
)
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def wrap(angle: np.ndarray) -> np.ndarray:
    """The same angle between -pi and pi."""
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def box_corners(boxes: np.ndarray) -> np.ndarray:
    """The 8 corners of n boxes, shape (n, 8, 3)."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 7)
    local = _SIGNS[None] * boxes[:, None, 3:6] / 2
    c, s = np.cos(boxes[:, 6, None]), np.sin(boxes[:, 6, None])
    x, y = local[..., 0], local[..., 1]
    return np.stack([c * x - s * y, s * x + c * y, local[..., 2]], axis=-1) + boxes[:, None, :3]


def points_in_box(points: np.ndarray, box: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """Mask of the points (n, 3) inside one box that is enlarged by margin on every side."""
    half = np.asarray(box[3:6]) / 2 + margin
    inside = np.abs(points[:, 0] - box[0]) <= np.hypot(half[0], half[1])
    close = np.flatnonzero(inside)  # most points are far away: test only these
    d = points[close, :3] - box[:3]
    c, s = np.cos(box[6]), np.sin(box[6])
    inside[close] = (
        (np.abs(c * d[:, 0] + s * d[:, 1]) <= half[0])
        & (np.abs(-s * d[:, 0] + c * d[:, 1]) <= half[1])
        & (np.abs(d[:, 2]) <= half[2])
    )
    return inside


def _rectangle(r: np.ndarray) -> np.ndarray:
    """Corners (n, 4, 2) of rectangles (x, y, length, width, yaw), counter-clockwise."""
    x, y = _SIGNS[None, :4, 0] * r[:, None, 2] / 2, _SIGNS[None, :4, 1] * r[:, None, 3] / 2
    c, s = np.cos(r[:, 4, None]), np.sin(r[:, 4, None])
    return np.stack([c * x - s * y + r[:, None, 0], s * x + c * y + r[:, None, 1]], axis=-1)


def _inside(points: np.ndarray, r: np.ndarray) -> np.ndarray:
    """For n rectangles: which of their own k points (n, k, 2) lie inside or on the border."""
    d = points - r[:, None, :2]
    c, s = np.cos(r[:, 4, None]), np.sin(r[:, 4, None])
    return (np.abs(c * d[..., 0] + s * d[..., 1]) <= r[:, None, 2] / 2 + 1e-9) & (
        np.abs(-s * d[..., 0] + c * d[..., 1]) <= r[:, None, 3] / 2 + 1e-9
    )


def common_area(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Area that the rectangles a[i] and b[i] (x, y, length, width, yaw) share, for n pairs.

    The shared area is a convex polygon. Its corners are the corners of one rectangle inside the
    other and the points where two edges cross. Sorted by angle around their middle, they give the
    area with the shoelace formula.
    """
    a, b = np.asarray(a, dtype=float).reshape(-1, 5), np.asarray(b, dtype=float).reshape(-1, 5)
    if not len(a):
        return np.zeros(0)
    b = b - np.concatenate([a[:, :2], np.zeros((len(a), 3))], axis=1)  # small numbers, less rounding
    a = np.concatenate([np.zeros((len(a), 2)), a[:, 2:]], axis=1)
    ca, cb = _rectangle(a), _rectangle(b)
    ea, eb = np.roll(ca, -1, axis=1) - ca, np.roll(cb, -1, axis=1) - cb  # edges as vectors
    p, r = ca[:, :, None], ea[:, :, None]
    q, s = cb[:, None], eb[:, None]
    cross = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
    parallel = np.abs(cross) < 1e-12
    safe = np.where(parallel, 1.0, cross)
    d = q - p
    t = (d[..., 0] * s[..., 1] - d[..., 1] * s[..., 0]) / safe
    u = (d[..., 0] * r[..., 1] - d[..., 1] * r[..., 0]) / safe
    hit = ~parallel & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    points = np.concatenate([ca, cb, (p + t[..., None] * r).reshape(len(a), 16, 2)], axis=1)
    valid = np.concatenate([_inside(ca, b), _inside(cb, a), hit.reshape(len(a), 16)], axis=1)
    count = valid.sum(axis=1)
    first = points[np.arange(len(a)), valid.argmax(axis=1)]
    points = np.where(valid[..., None], points, first[:, None])  # unused places repeat a corner
    middle = np.where(valid[..., None], points, 0).sum(axis=1) / np.maximum(count, 1)[:, None]
    d = points - middle[:, None]
    order = np.argsort(np.arctan2(d[..., 1], d[..., 0]), axis=1)
    x, y = np.take_along_axis(d[..., 0], order, 1), np.take_along_axis(d[..., 1], order, 1)
    area = 0.5 * np.abs((x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1)).sum(axis=1))
    return np.where(count >= 3, area, 0.0)


def paired_iou(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """IoU of the boxes a[i] and b[i]: (seen from above, in 3D)."""
    a, b = np.asarray(a, dtype=float).reshape(-1, 7), np.asarray(b, dtype=float).reshape(-1, 7)
    flat = [0, 1, 3, 4, 6]
    shared = common_area(a[:, flat], b[:, flat])
    height = np.clip(
        np.minimum(a[:, 2] + a[:, 5] / 2, b[:, 2] + b[:, 5] / 2)
        - np.maximum(a[:, 2] - a[:, 5] / 2, b[:, 2] - b[:, 5] / 2),
        0,
        None,
    )
    area_a, area_b = a[:, 3] * a[:, 4], b[:, 3] * b[:, 4]
    volume = shared * height
    return (
        shared / np.maximum(area_a + area_b - shared, 1e-12),
        volume / np.maximum(area_a * a[:, 5] + area_b * b[:, 5] - volume, 1e-12),
    )


def iou_matrix(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """IoU of every box in a with every box in b: (seen from above, in 3D), each (len(a), len(b))."""
    a, b = np.asarray(a, dtype=float).reshape(-1, 7), np.asarray(b, dtype=float).reshape(-1, 7)
    above, full = np.zeros((len(a), len(b))), np.zeros((len(a), len(b)))
    reach = (np.hypot(a[:, 3], a[:, 4])[:, None] + np.hypot(b[:, 3], b[:, 4])[None]) / 2
    distance = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    i, j = np.nonzero(distance < reach)  # only these pairs can touch each other
    above[i, j], full[i, j] = paired_iou(a[i], b[j])
    return above, full


def suppress(boxes: np.ndarray, scores: np.ndarray, limit: float) -> np.ndarray:
    """Non-maximum suppression: indices of the kept boxes, best first. A box is dropped if a better
    one overlaps it (seen from above) by more than limit."""
    order = np.argsort(-scores, kind="stable")
    overlap = iou_matrix(boxes[order], boxes[order])[0] > limit
    dropped = np.zeros(len(order), dtype=bool)
    for i in range(len(order)):
        if not dropped[i]:
            dropped[i + 1 :] |= overlap[i, i + 1 :]
    return order[~dropped]
