"""The check that finds a turned camera, on made-up pictures."""

import numpy as np

from fusion3d import watch
from fusion3d.camera import Mounting
from fusion3d.convert import read_points


def test_jumps_are_points_in_front_of_something_far_away():
    around = np.radians(np.arange(-20, 20, 0.2))
    away = np.where(np.abs(np.degrees(around)) < 3, 10.0, 30.0)  # a box 10 m away in front of a wall
    points = np.stack([away * np.cos(around), away * np.sin(around), 0 * away, 0 * away, 0 * away], axis=1)
    found, weight = watch.jumps(points[::-1])
    assert len(found) == 2 and np.allclose(np.linalg.norm(found, axis=1), 10) and np.all(weight > 2)
    assert np.allclose(sorted(np.degrees(np.arctan2(found[:, 1], found[:, 0]))), [-2.8, 2.8], atol=0.21)


def test_the_angle_of_a_turned_camera_is_found_and_corrected(world):
    curves = {f: watch.fit_curve(f) for f in world}
    together = np.sum(list(curves.values()), axis=0)
    for error in (-4.0, 0.0, 2.5):
        left, clear = watch.remaining(together, error)
        assert abs(left) <= 0.3 and clear > 0


def test_a_turned_camera_only_moves_the_curve(world):
    """So the curve of one picture is enough to test every error."""
    turned, straight = watch.fit_curve(world[0], Mounting(yaw=2.0)), watch.fit_curve(world[0])
    assert np.corrcoef(turned[20:-40], straight[40:-20])[0, 1] > 0.98


def test_only_pictures_of_the_same_drive_are_added(world):
    one = np.ones(len(watch.ANGLES))
    summed = watch.recent({f: one for f in world}, 5)
    assert sorted(v[0] for v in summed.values()) == [1, 1, 1, 1, 2, 2, 2, 2]  # two frames in every drive


def test_without_jumps_there_is_no_answer(world, monkeypatch):
    monkeypatch.setattr(watch, "read_points", lambda f: read_points(f)[:20])
    assert not watch.fit_curve(world[0]).any()
    assert watch.remaining(watch.fit_curve(world[0]))[1] < watch.CLEAR
