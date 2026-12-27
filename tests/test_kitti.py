import numpy as np

from fusion3d import kitti
from fusion3d.geometry import wrap


def test_boxes_survive_the_way_to_kitti_and_back(world):
    calib = kitti.calibration(0)
    rng = np.random.default_rng(0)
    n = 50
    boxes = np.column_stack(
        [
            rng.uniform(5, 45, n),
            rng.uniform(-3, 3, n),
            rng.uniform(-1.5, 0, n),
            rng.uniform(0.5, 5, (n, 3)),
            rng.uniform(-np.pi, np.pi, n),
        ]
    )
    objects = kitti.boxes_to_objects(boxes, np.full(n, "Car", dtype=object), np.ones(n), calib, (1242, 375))
    assert len(objects) == n
    back = kitti.boxes_to_lidar(objects, calib)
    assert np.allclose(back[:, :6], boxes[:, :6], atol=1e-6)
    assert np.abs(wrap(back[:, 6] - boxes[:, 6])).max() < 2e-3  # the two frames are not exactly parallel to the road


def test_label_files_survive_parsing(world):
    objects = kitti.labels(0)
    again = kitti.Objects.parse(objects.format())
    assert again.name.tolist() == objects.name.tolist() and "DontCare" in again.name
    assert np.allclose(again.location, objects.location) and np.allclose(again.box2d, objects.box2d)


def test_boxes_beside_and_behind_the_camera():
    calib = kitti.Calibration(
        np.array([[700.0, 0, 600, 0], [0, 700, 180, 0], [0, 0, 1, 0]]),
        np.array([[0.0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]]),
    )
    boxes = np.array(
        [[20, 0, 0, 4, 2, 1.5, 0], [1, 2, 0, 4, 2, 1.5, 0], [-10, 0, 0, 4, 2, 1.5, 0], [10, 40, 0, 4, 2, 1.5, 0]],
        dtype=float,
    )
    rectangle, visible = kitti.image_boxes(boxes, calib, (1200, 360))
    assert visible.tolist() == [True, True, False, False]
    assert np.isclose(rectangle[0].reshape(2, 2).mean(axis=0), [600, 180]).all()
    assert rectangle[1, 0] == 0 and np.isfinite(rectangle[1]).all()  # partly behind the camera, cut off at the border


def test_no_drive_is_in_two_sets(world):
    sets = kitti.splits()
    drives = {name: {kitti.drives()[f][0] for f in frames} for name, frames in sets.items()}
    assert (
        not drives["fit"] & drives["dev"] and not drives["fit"] & drives["test"] and not drives["dev"] & drives["test"]
    )
    assert sum(len(f) for f in sets.values()) == 12 and all(sets.values())


def test_study_frames_are_a_fixed_part_of_the_test_frames(world):
    assert set(kitti.study_frames()) <= set(kitti.splits()["test"])
    assert kitti.study_frames() == kitti.study_frames() and len(kitti.study_frames()) == 2
