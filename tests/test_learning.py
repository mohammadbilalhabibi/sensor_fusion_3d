"""Targets, losses, network and training."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fusion3d import publish
from fusion3d import train as training
from fusion3d.config import CLASSES
from fusion3d.dataset import (
    ObjectLibrary,
    Variation,
    batch,
    cut_window,
    example,
    load_scene,
    move_scene,
    network_inputs,
    no_camera,
    paste_objects,
    training_example,
)
from fusion3d.detections import Detections, detect
from fusion3d.geometry import iou_matrix, paired_iou, points_in_box, wrap
from fusion3d.losses import heat_loss, overlap_loss, total_loss
from fusion3d.model import LIDAR_COLUMNS, Detector
from fusion3d.targets import SHAPE, Decoding, decode, encode


def some_boxes(n: int = 40, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Boxes on a wide grid, so that no two share an output cell."""
    rng = np.random.default_rng(seed)
    place = np.array([(x, y) for x in np.arange(5, 48, 6.0) for y in np.arange(-22, 23, 7.0)])[:n] + rng.uniform(
        -1, 1, (n, 2)
    )
    kinds = np.arange(n) % 3
    size = np.array([[3.9, 1.6, 1.5], [0.8, 0.6, 1.75], [1.75, 0.6, 1.75]])[kinds] * rng.uniform(0.9, 1.1, (n, 3))
    return np.column_stack([place, rng.uniform(-1, 0, n), size, rng.uniform(-np.pi, np.pi, n)]), np.array(
        CLASSES, dtype=object
    )[kinds]


def answers(boxes: np.ndarray, names: np.ndarray, seen: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """What a perfect network would say."""
    t = encode(boxes, names, np.ones(len(boxes), dtype=bool) if seen is None else seen)
    values = np.zeros((11, *SHAPE), dtype=np.float32)
    values[:10, t.cell // SHAPE[1], t.cell % SHAPE[1]] = t.values.T
    values[10] = 5
    return np.where(t.heat == 1, 6.0, -8.0), values


def test_perfect_answers_give_the_boxes_back():
    boxes, names = some_boxes()
    found, kinds, scores = decode(*answers(boxes, names), Decoding())
    assert len(found) == len(boxes)
    pair = iou_matrix(boxes, found)[1].argmax(axis=1)
    assert np.allclose(paired_iou(boxes, found[pair])[1], 1, atol=1e-5)
    assert np.abs(wrap(boxes[:, 6] - found[pair, 6])).max() < 1e-5  # also the front is at the right end
    assert [CLASSES[k] for k in kinds[pair]] == names.tolist()


def test_vans_and_unseen_objects_are_not_judged():
    boxes, names = some_boxes(3)
    names[0] = "Van"
    t = encode(boxes, names, np.array([True, False, True]))
    row, column = ((boxes[:, 0]) / 0.4).astype(int), ((boxes[:, 1] + 25.6) / 0.4).astype(int)
    assert not t.mask[0, row[0], column[0]] and not t.mask[1, row[1], column[1]] and t.mask[2, row[2], column[2]]
    assert t.objects == 1 and t.heat[:2].max() == 0


def test_heat_loss_ignores_masked_cells_and_punishes_the_rest():
    wanted, mask = torch.zeros(1, 1, 4, 4), torch.ones(1, 1, 4, 4, dtype=torch.bool)
    wanted[0, 0, 1, 1] = 1
    answer = torch.full((1, 1, 4, 4), -6.0)
    answer[0, 0, 1, 1] = 6
    good = heat_loss(answer, wanted, mask, 1)
    answer[0, 0, 3, 3] = 6  # a false alarm
    bad = heat_loss(answer, wanted, mask, 1)
    mask[0, 0, 3, 3] = False
    assert good < 1e-4 and bad > 5 and heat_loss(answer, wanted, mask, 1) < 1e-4


def test_overlap_loss_is_one_minus_the_true_overlap():
    boxes, _ = some_boxes()
    rng = np.random.default_rng(1)
    got, wanted = np.zeros((len(boxes), 11)), np.zeros((len(boxes), 10))
    other = boxes.copy()
    other[:, 3:6] *= np.exp(rng.normal(0, 0.2, (len(boxes), 3)))
    got[:, 3:6] = np.log(other[:, 3:6])
    loss = overlap_loss(torch.tensor(got), torch.tensor(wanted), torch.tensor(boxes)).numpy()
    assert np.allclose(1 - loss, paired_iou(boxes, other)[1])
    got[:, 0] = 100  # far away: no overlap, but still a direction to improve
    far = torch.tensor(got, requires_grad=True)
    overlap_loss(far, torch.tensor(wanted), torch.tensor(boxes)).sum().backward()
    assert (far.grad[:, 0] != 0).all()


def test_pasted_objects_touch_nothing_and_bring_their_points(world):
    library = ObjectLibrary(world)
    assert min(len(v) for v in library.box.values()) > 0
    for frame in world:
        before = load_scene(frame)
        scene = paste_objects(before, library, no_camera, (12, 8, 8), np.random.default_rng(frame))
        new = scene.boxes[len(before.boxes) :]
        assert np.triu(iou_matrix(scene.boxes, scene.boxes)[0], 1)[:, len(before.boxes) :].max(initial=0) == 0
        assert all(points_in_box(scene.points, b, 0.01).sum() >= 5 for b in new)
        assert len(scene.points) == len(scene.paint)


def test_moving_a_frame_keeps_points_in_their_boxes_and_their_paint(world):
    scene = load_scene(world[0], lambda frame, points: np.repeat(points[:, 3:4], 5, axis=1))
    inside = [points_in_box(scene.points, b, 0.02).sum() for b in scene.boxes]
    moved = move_scene(scene, Variation(), np.random.default_rng(3))
    again = [points_in_box(moved.points, b, 0.02).sum() for b in moved.boxes]
    assert np.allclose(inside, again, atol=2) and max(inside) > 50
    assert np.allclose(moved.paint[:, 0], moved.points[:, 3])
    assert not np.allclose(moved.boxes, scene.boxes)


def test_the_order_of_the_points_does_not_matter(world):
    torch.manual_seed(0)
    model, scene = Detector().eval(), load_scene(world[0])
    order = np.random.default_rng(0).permutation(len(scene.points))
    with torch.inference_mode():
        a = model(*batch([network_inputs(scene.points, scene.paint)]))
        b = model(*batch([network_inputs(scene.points[order], scene.paint[order])]))
    assert all(torch.allclose(x, y, atol=1e-4) for x, y in zip(a, b, strict=True))


def test_the_camera_has_no_influence_before_the_fusion_training(world):
    torch.manual_seed(0)
    model, scene = Detector().eval(), load_scene(world[0])
    paint = np.random.default_rng(0).random(scene.paint.shape)
    with torch.inference_mode():
        a, b = (model(*batch([network_inputs(scene.points, p)])) for p in (scene.paint, paint))
        assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
        model.points.first[0].weight[:, LIDAR_COLUMNS:] = 0.1
        assert not torch.equal(a[0], model(*batch([network_inputs(scene.points, paint)]))[0])


def test_frames_in_a_batch_do_not_influence_each_other(world):
    torch.manual_seed(0)
    model = Detector().eval()
    examples = [network_inputs(s.points, s.paint) for s in (load_scene(f) for f in world[:3])]
    with torch.inference_mode():
        together = model(*batch(examples))[0]
        alone = torch.cat([model(*batch([e]))[0] for e in examples])
    assert torch.allclose(together, alone, atol=1e-4)


def test_the_learning_rate_rises_and_falls():
    plan = training.Plan("lidar", 4000, 1)
    rates = [training.learning_rate(i, plan) for i in range(plan.steps + 1)]
    assert rates[0] == pytest.approx(0.0003) and max(rates) == pytest.approx(0.003) and np.argmax(rates) == 300
    assert rates[-1] < 1e-5


def test_one_repeat_is_complete_before_the_next_one_begins(monkeypatch):
    plans, steps = training.study_plan(2), {}
    monkeypatch.setattr(training, "done", lambda name: steps.get(name, 0))
    order = []
    while name := training.next_run(plans):
        order.append(name)
        steps[name] = min(steps.get(name, 0) + 6000, plans[name].steps)
    first = ["base_1", "base_1", "lidar_1", "fusion_1", "robust_1"]
    assert order == first + [name.replace("1", "2") for name in first]


def test_a_detector_never_continues_after_its_first_network_was_replaced(world):
    torch.manual_seed(0)
    training.Training("first", training.Plan("lidar", 4, 1)).store()
    plan = training.Plan("lidar", 4, 2, start="first")
    training.Training("second", plan).store()
    training.Training("second", plan)  # nothing has changed
    training.Training("first", training.Plan("lidar", 4, 1)).store()  # the same weights: still fine
    training.Training("second", plan)
    first = training.Training("first", training.Plan("lidar", 4, 1))
    first.step = 1
    first.store()
    with pytest.raises(SystemExit, match="other weights"):
        training.Training("second", plan)


def test_a_detector_waits_until_its_first_network_is_finished(world, monkeypatch, capsys):
    plans = {"half": training.Plan("lidar", 8, 1), "next": training.Plan("lidar", 4, 2, start="half")}
    training.Training("half", plans["half"]).store()  # step 0 of 2
    monkeypatch.setattr(training, "study_plan", lambda repeats: plans)
    monkeypatch.setattr("sys.argv", ["train", "--all", "--only", "next"])
    with pytest.raises(SystemExit) as stop:
        training.main()
    assert stop.value.code == training.NOT_FINISHED and "next waits until half is finished" in capsys.readouterr().out
    assert not (training.RUNS / "next").exists()


def test_two_programs_never_write_to_the_same_training(world):
    plan = training.Plan("lidar", 4, 1)
    training.Training("shared", plan).store()
    one, two = training.Training("shared", plan), training.Training("shared", plan)
    one.store()
    one.store()  # the own checkpoint is no problem
    with pytest.raises(SystemExit, match="another program"):
        two.store()


def test_a_checkpoint_counts_the_steps_of_every_device_and_can_be_loaded_everywhere(world):
    plan = training.Plan("lidar", 4, 1, batch=1)
    assert training.Training("counted", plan).run()
    stored = torch.load(training.RUNS / "counted" / "last.pt", weights_only=True)
    assert stored["steps_on"] == {"cpu": 4} == training.Training("counted", plan).steps_on
    assert training.on_processor(stored)["plan"] == stored["plan"]


def test_a_camera_training_never_uses_the_scores_of_another_image_network(world, monkeypatch, tmp_path):
    monkeypatch.setattr(training, "SCORES", tmp_path)
    monkeypatch.setattr(training, "WEIGHTS", tmp_path)
    (tmp_path / "image_network.pt").write_bytes(b"old network of a copied folder")
    plan, note = training.Plan("fusion", 4, 1), tmp_path / "clean" / "network.txt"
    with pytest.raises(SystemExit) as stop:  # no scores at all: wait, never compute them with a network of unknown age
        training.complete_scores(training.Training("camera", plan), 1)
    assert stop.value.code == training.NOT_FINISHED and not note.parent.exists()
    note.parent.mkdir()
    note.write_text("checksum of the new network")
    with pytest.raises(SystemExit):
        training.complete_scores(training.Training("camera", plan), 1)
    (tmp_path / "image_network.pt").write_bytes(b"new network")
    note.write_text(training.checksum(tmp_path / "image_network.pt"))
    asked = []
    monkeypatch.setattr(training.subprocess, "run", lambda command, check: asked.append(command))
    one = training.Training("camera", plan)
    training.complete_scores(one, 1)
    assert len(asked) == 1  # only the missing frames of the right network are added
    one.store()
    note.write_text("a later network")
    with pytest.raises(SystemExit, match="another image network"):
        training.Training("camera", plan)


def test_detectors_that_are_not_comparable_are_not_published(world, monkeypatch, tmp_path):
    monkeypatch.setattr(publish, "WEIGHTS", tmp_path)
    (tmp_path / "image_network.pt").write_bytes(b"network")
    network = training.checksum(tmp_path / "image_network.pt")

    def store(kind: str, **other: object) -> None:
        content = {"origin": "a", "frames": [1, 2], "code": "c", "image_network": None if kind == "lidar" else network}
        (publish.RUNS / f"{kind}_7").mkdir(parents=True, exist_ok=True)
        torch.save(content | other, publish.RUNS / f"{kind}_7" / "last.pt")

    for kind in training.KINDS:
        store(kind)
    publish.check_repeat("7")
    for change in ({"frames": [1, 2, 3]}, {"origin": "b"}, {"image_network": "old"}):
        store("robust", **change)
        with pytest.raises(SystemExit):
            publish.check_repeat("7")
    monkeypatch.setattr(publish, "RESULTS", tmp_path)
    store("lidar", step=5, plan={"seed": 1})  # a checkpoint without the counter was made on the processor
    store("robust", step=5, plan={"seed": 1}, steps_on={"cpu": 2, "cuda": 3})
    publish.note(["robust_7"])
    publish.note(["lidar_7"])
    facts = json.loads((tmp_path / "training.json").read_text())
    assert facts["lidar_7"]["steps_on"] == {"cpu": 5} and facts["robust_7"]["steps_on"] == {"cpu": 2, "cuda": 3}
    assert facts["robust_7"]["frames"] == 2


def test_the_plan_treats_all_detectors_of_a_repeat_equally():
    plans = training.study_plan(2)
    for r in (1, 2):
        group = [plans[f"{kind}_{r}"] for kind in training.KINDS]
        assert len({replace(p, kind="") for p in group}) == 1 and group[0].start == f"base_{r}"
    assert plans["base_1"].seed != plans["base_2"].seed and plans["lidar_1"].seed != plans["lidar_2"].seed


def test_an_interrupted_training_continues_where_it_stopped(world, monkeypatch):
    """Two steps and then two more give the same network as four in one go."""
    plan, clock = training.Plan("lidar", 4, 1, batch=1), SimpleNamespace(now=0.0)

    def slow_loss(*args):
        clock.now += 100  # every step takes 100 seconds
        return total_loss(*args)

    monkeypatch.setattr(training, "total_loss", slow_loss)
    monkeypatch.setattr(training.time, "time", lambda: clock.now)
    assert training.Training("whole", plan).run(minutes=60)
    assert not training.Training("parts", plan).run(minutes=3)
    assert torch.load(training.RUNS / "parts" / "last.pt", weights_only=True)["step"] == 2
    assert training.Training("parts", plan).run(minutes=60)
    inputs = batch([network_inputs((scene := load_scene(world[0])).points, scene.paint)])
    a, b = (training.load_model(training.RUNS / run / "last.pt")(*inputs)[0] for run in ("whole", "parts"))
    assert torch.allclose(a, b, atol=1e-3)


def test_detectors_of_a_repeat_see_the_same_frames_and_changes(world, monkeypatch):
    """Only the camera columns may be different, also with a camera that fails at random."""
    folder = training.SCORES / "clean"
    folder.mkdir(parents=True, exist_ok=True)
    for frame in range(12):
        np.save(
            folder / f"{frame:06d}.npy", np.random.default_rng(frame).integers(0, 255, (5, 72, 232), dtype=np.uint8)
        )
    batches = {}
    for kind in training.KINDS:
        one = training.Training(f"same_{kind}", training.Plan(kind, 40, 5))
        one.library = ObjectLibrary(one.frames)
        batches[kind] = [one.prepare(step) for step in range(3)]
    for a, b, c in zip(*batches.values(), strict=True):
        assert a[0] == b[0] == c[0]
        points = [x[1][0] for x in (a, b, c)]
        assert torch.equal(points[0][:, :LIDAR_COLUMNS], points[1][:, :LIDAR_COLUMNS])
        assert torch.equal(points[0][:, :LIDAR_COLUMNS], points[2][:, :LIDAR_COLUMNS])
        assert not points[0][:, LIDAR_COLUMNS:].any() and points[1][:, LIDAR_COLUMNS:].any()
        assert all(np.array_equal(s.heat, t.heat) for s, t in zip(a[2], c[2], strict=True))
    assert any(not torch.equal(b[1][0], c[1][0]) for b, c in zip(batches["fusion"], batches["robust"], strict=True))


def test_a_window_shows_the_same_objects_at_the_same_place(world):
    """What the network should answer inside the window is exactly the same part of the whole answer."""
    scene, rng = load_scene(world[1]), np.random.default_rng(0)
    whole = example(scene)
    for _ in range(5):
        part = cut_window(whole, 160, rng)
        (a, b), t = part.targets.corner, part.targets
        assert t.heat.shape == (3, 80, 80) and np.array_equal(t.heat, whole.targets.heat[:, a : a + 80, b : b + 80])
        assert t.objects == (t.heat == 1).sum()
        row, column = t.cell // SHAPE[1] - a, t.cell % SHAPE[1] - b
        assert row.min(initial=0) >= 0 and row.max(initial=0) < 80 and column.max(initial=0) < 80
        assert part.cell.max() < 160 * 160 and len(part.cell) == len(part.inputs)


def test_one_step_of_learning_lowers_the_loss(world):
    torch.manual_seed(0)
    model, library = Detector(), ObjectLibrary(world)
    examples = [
        training_example(f, library, no_camera, Variation((0, 0, 0), 0, 0, 0, 256), np.random.default_rng(0))
        for f in world[:2]
    ]
    inputs, targets = batch(examples), [e.targets for e in examples]
    optimizer, losses = torch.optim.AdamW(model.parameters(), 0.002), []
    for _ in range(4):
        loss, _ = total_loss(*model(*inputs), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.8 * losses[0]


def test_detections_survive_saving(world, tmp_path):
    torch.manual_seed(0)
    found = detect(Detector(), world[:2], how=Decoding(lowest=0.005))
    found.save(tmp_path / "found.npz")
    again = Detections.load(tmp_path / "found.npz")
    assert again.frames == found.frames and sum(len(b) for b in found.boxes) > 0
    assert all(np.allclose(a, b, atol=1e-4) for a, b in zip(again.boxes, found.boxes, strict=True))
