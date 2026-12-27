"""Painting points with image scores, wrong mountings and broken pictures."""

import numpy as np
import pytest
import torch

from fusion3d import camera, faults, fit_readout, kitti, store_scores
from fusion3d.camera import CELLS, CameraPainter, Mounting, look_up
from fusion3d.config import SCORES
from fusion3d.dataset import load_scene
from scripts import image_network


@pytest.fixture(scope="module")
def stored(world) -> list[int]:
    """Score maps that say how far to the right (first kind) and how far down (second kind) a cell is."""
    (SCORES / "clean").mkdir(parents=True, exist_ok=True)
    scores = np.zeros((5, *CELLS), dtype=np.float32)  # real files hold whole numbers; here exact positions matter
    scores[0], scores[1] = np.linspace(0, 255, CELLS[1])[None], np.linspace(0, 255, CELLS[0])[:, None]
    scores[4] = 255
    for frame in range(12):
        np.save(SCORES / "clean" / f"{frame:06d}.npy", scores)
    return world


def test_look_up_between_cells_and_outside():
    scores = np.arange(12, dtype=np.float32).reshape(1, 3, 4)
    size = (400, 300)  # one cell is 100 x 100 pixels
    middle = np.array([[49.5, 49.5], [349.5, 249.5], [99.5, 49.5], [49.5, 99.5]])
    assert np.allclose(look_up(scores, middle, size)[:, 0], [0, 11, 0.5, 2])
    outside = np.array([[-1, 50], [400, 50], [50, 300], [np.nan, 5]])
    assert np.all(look_up(scores, outside, size) == 0)


def test_painted_scores_belong_to_the_pixel_of_the_point(stored):
    scene = load_scene(stored[0], CameraPainter())
    pixel = kitti.calibration(stored[0]).to_pixel(scene.points[:, :3].astype(float))[0]
    inside = np.all((pixel > 10) & (pixel < [1230, 365]), axis=1)
    assert inside.mean() > 0.9
    assert np.abs(scene.paint[inside, 0] - pixel[inside, 0] / 1242).max() < 0.01
    assert np.abs(scene.paint[inside, 1] - pixel[inside, 1] / 375).max() < 0.02


def test_a_camera_that_is_off_gives_zeros(stored):
    assert not load_scene(stored[0], CameraPainter(off=True)).paint.any()


def test_one_degree_moves_the_picture_by_13_pixels(stored):
    """721.5 pixels focal length * tan(1 degree) = 12.6 pixels, the number that the README names."""
    points = load_scene(stored[0]).points
    ahead = points[np.abs(points[:, 1]) < 0.05 * points[:, 0]]
    right, turned = (
        CameraPainter()(stored[0], ahead)[:, 0],
        CameraPainter(mounting=Mounting(yaw=1))(stored[0], ahead)[:, 0],
    )
    assert np.allclose((turned - right) * 1242, 12.6, atol=0.4)
    shifted = CameraPainter(mounting=Mounting(shift=(0.2, 0, 0)))(stored[0], ahead)[:, 0]
    assert np.allclose((shifted - right) * 1242, 721.5 * 0.2 / (ahead[:, 0] - 0.27), atol=1.5)  # less for far points


def test_mounting_turns_and_moves_without_bending():
    m = Mounting(3, -1, 2, (0.1, 0.2, 0.3)).matrix()
    assert np.allclose(m[:3, :3] @ m[:3, :3].T, np.eye(3)) and np.isclose(np.linalg.det(m[:3, :3]), 1)
    assert np.allclose(Mounting().matrix(), np.eye(4))


def test_failures_in_training_are_the_announced_mixture():
    kinds = [camera.failing_painter(np.random.default_rng(i)) for i in range(3000)]
    clean, off = np.mean([k == CameraPainter() for k in kinds]), np.mean([k.off for k in kinds])
    assert abs(clean - 0.5) < 0.04 and abs(off - 0.2) < 0.03
    assert max(abs(k.mounting.yaw) for k in kinds) <= 5 and {k.pictures for k in kinds} == {"clean"}


def test_scores_of_two_image_networks_are_never_mixed(world, monkeypatch, tmp_path):
    monkeypatch.setattr(store_scores, "SCORES", tmp_path / "scores")
    monkeypatch.setattr(store_scores, "WEIGHTS", tmp_path)
    monkeypatch.setattr(store_scores, "image_network", lambda: None)
    monkeypatch.setattr(store_scores, "runner", lambda *_: lambda image: (np.full((5, 5, 2, 2), 0.2),))
    (tmp_path / "image_network.pt").write_bytes(b"first")
    assert store_scores.store(world[:2], "clean") == 2
    assert store_scores.store(world[:3], "clean") == 1
    (tmp_path / "image_network.pt").write_bytes(b"second")
    with pytest.raises(SystemExit, match="another image network"):
        store_scores.store(world[:4], "clean")


def test_a_fitting_frame_gets_the_layer_that_never_saw_its_drive(world, monkeypatch):
    splits, quarters = kitti.splits(), camera.quarter_of_drive()
    assert set(quarters) == {kitti.drives()[f][0] for f in splits["fit"]}
    assert [store_scores.layer_for(f) for f in splits["dev"] + splits["test"]] == [0] * len(
        splits["dev"] + splits["test"]
    )
    rng, drives = np.random.default_rng(0), kitti.drives()
    rows = [f for f in splits["fit"] for _ in range(100)]
    answer = rng.integers(0, 5, len(rows))
    quarter = np.array([quarters[drives[f][0]] for f in rows])
    features = rng.normal(0, 1, (len(rows), camera.FEATURES))
    features[np.arange(len(rows)), answer] += 6.0
    data = {"features": features, "answer": answer, "quarter": quarter}
    layers = fit_readout.without_each_quarter(data)
    assert len(layers) == camera.QUARTERS
    for q, layer in enumerate(layers):  # every layer has learned, also for the quarter that it never saw
        right = layer(torch.from_numpy(features.astype(np.float32))).argmax(dim=1).numpy() == answer
        assert not (quarter == q).any() or right[quarter == q].mean() > 0.8  # guessing: 0.2
    # Two fits of the same points differ a little (rounding), so the points that go into each fit are compared.
    monkeypatch.setattr(fit_readout, "fit", lambda points, kinds: (points, kinds))
    for q, (points, kinds) in enumerate(fit_readout.without_each_quarter(data)):
        assert np.array_equal(points, features[quarter != q]) and np.array_equal(kinds, answer[quarter != q])


def test_the_first_of_all_scores_is_the_normal_answer():
    torch.manual_seed(0)
    network = camera.ImageNetwork().eval()
    with torch.inference_mode():
        image = torch.rand(1, 3, 64, 96)
        everything, normal = network.all_scores(image), network(image)
    assert everything.shape == (5, 5, 8, 12) and torch.allclose(everything[:1], normal)
    assert torch.allclose(everything.sum(dim=1), torch.ones(5, 8, 12))


def test_broken_pictures(world):
    clean = faults.PICTURES["clean"](8).astype(float)
    mean = {k: faults.PICTURES[k](8).mean() for k in ("black", "dark", "bright", "blurred")}
    assert mean["black"] == 0 and mean["dark"] < 0.4 * clean.mean() and mean["bright"] > 1.3 * clean.mean()
    assert abs(mean["blurred"] - clean.mean()) < 1
    assert np.array_equal(faults.PICTURES["noise"](8), faults.PICTURES["noise"](9))
    assert np.array_equal(faults.PICTURES["dark"](8), faults.PICTURES["dark"](8))


def test_a_frozen_camera_shows_the_newest_picture_that_is_old_enough(world):
    """In the made-up drives two frames follow each other after one second."""
    assert faults.earlier_frame(9) == 8 and faults.earlier_frame(8) == 8  # frame 8 is the first of its drive
    assert np.array_equal(faults.PICTURES["frozen"](9), faults.PICTURES["clean"](8))


def test_the_network_put_together_from_two_files_is_the_complete_one(monkeypatch, tmp_path):
    whole, original = camera.ImageNetwork().state_dict(), tmp_path / "original.pth"
    names = {"head": "classifier"}  # as torchvision calls this part
    parts = {names.get(k.split(".")[0], k.split(".")[0]) + k[k.index(".") :]: v for k, v in whole.items()}
    torch.save({k: v for k, v in parts.items() if not k.startswith(image_network.OWN)}, original)
    for module in (camera, image_network):
        monkeypatch.setattr(module, "WEIGHTS", tmp_path)
    torch.save(whole, tmp_path / "image_network.pt")
    image_network.split()
    (tmp_path / "image_network.pt").unlink()
    image_network.build(original)
    built = camera.image_network().state_dict()
    assert list(built) == list(whole) and all(torch.equal(built[k], whole[k]) for k in whole)
