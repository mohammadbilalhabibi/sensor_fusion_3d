"""Bootstrap, break-even point, final test runner, converter and baseline."""

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch
from sklearn.isotonic import IsotonicRegression

from fusion3d import baseline, convert, kitti, measure, study
from fusion3d.config import COMPACT, ROOT, SCORES
from fusion3d.convert import STEP, beam_numbers, compact_points, read_points
from fusion3d.dataset import load_scene
from fusion3d.detections import Detections, detect
from fusion3d.kitti_eval import count, prepare
from fusion3d.model import Detector, Size
from fusion3d.targets import Decoding
from fusion3d.uncertainty import UnitCounts, blocks, break_even, count_by_unit, draw, harm_from, interval, never_rising
from scripts import camera_off, decide_test, development, figures, fill_readme, interval_check, one_drive


def test_break_even_is_where_the_gain_of_the_camera_ends():
    errors = np.array([0.0, 1.0, 2.0, 4.0])
    gain = np.array([[3, 1, -1, -5], [-1, -2, -2, -2], [2, 2, 2, 2], [3, 0, -1, -1], [1, -1, 1, -1]], dtype=float)
    assert break_even(errors, gain).tolist() == [1.5, 0.0, np.inf, 1.0, 1.0]
    noisy = np.array([[-2, -2, -2, 0.1], [-1, 0.5, -1, -1], [2, -0.5, 0.4, -3]])  # a late rise is noise, not help
    assert np.allclose(break_even(errors, noisy), [0.0, 0.0, 2 / 2.05], atol=1e-9)


def test_a_smoothed_gain_never_rises_and_is_the_closest_one():
    rng = np.random.default_rng(0)
    gain = rng.normal(0, 1, (50, 8))
    ours = never_rising(gain)
    judge = IsotonicRegression(increasing=False)
    assert np.allclose(ours, [judge.fit_transform(np.arange(8), row) for row in gain])


def test_harm_needs_every_repeat():
    errors, rng = np.array([0.0, 1.0, 2.0]), np.random.default_rng(0)
    noise = np.concatenate([np.zeros((1, 3)), rng.normal(0, 0.1, (500, 3))])
    good, bad = np.array([2.0, -1.0, -3.0]) + noise, np.array([2.0, 0.5, -3.0]) + noise
    assert measure.certain_harm(errors, np.stack([good, good]))["harm_from"] == 1.0
    both = measure.certain_harm(errors, np.stack([good, bad]))
    assert both["harm_from_mean"] == 1.0 and both["harm_from"] == 2.0
    assert measure.certain_harm(errors, np.stack([good, bad + 5]))["harm_from"] is None


def test_harm_is_only_certain_where_the_whole_interval_is_below_zero():
    errors, rng = np.array([0.0, 1.0, 2.0, 4.0]), np.random.default_rng(0)
    gain = np.array([1.0, -0.5, -3.0, -6.0]) + np.concatenate([np.zeros((1, 4)), rng.normal(0, 1, (2000, 4))])
    assert harm_from(errors, gain) == 2.0
    assert harm_from(errors, gain + 10) is None


def test_blocks_are_ten_seconds_of_one_drive(world):
    places = [kitti.drives()[f] for f in world]
    names = blocks(world)
    assert all(n.split("/")[0] == drive for n, (drive, _) in zip(names, places, strict=True))
    for (d, i), m in zip(places, names, strict=True):
        assert m == f"{d}/{i // 100:02d}"


def random_detections(seed: int, frames: int = 300) -> tuple[list, list[str]]:
    """Cars that are found with a score that says something, plus false alarms."""
    from test_metric import objects

    rng, truth, found = np.random.default_rng(seed), [], []
    for _ in range(frames):
        n = rng.integers(0, 5)
        truth.append(objects([("Car", 10.0 * i, 20.0, 60, 0) for i in range(n)]))
        hits = [
            ("Car", 10.0 * i + rng.normal(0, 0.2), 20.0, 60, rng.normal(1, 1)) for i in range(n) if rng.random() < 0.8
        ]
        found.append(objects(hits + [("Car", 10.0 * i, 60.0, 60, rng.normal(0, 1)) for i in range(rng.integers(0, 4))]))
    return prepare(truth, found), [f"drive_{i % 4}/{i % 12:02d}" for i in range(frames)]


@pytest.mark.parametrize("seed", range(4))
def test_the_grid_of_score_limits_agrees_with_the_official_rule(seed):
    frames, units = random_detections(seed, 120)
    counts = count_by_unit(frames, units, "Car", 0)
    assert counts.average_precision(draw(12)[:1])[0] == pytest.approx(
        count(frames, "Car", 0).average_precision(), abs=0.4
    )


def test_the_grid_is_right_with_many_weak_false_alarms():
    """Most detections of a real detector are weak and wrong; the limits must still lie where the right ones are."""
    from test_metric import objects

    rng, truth, found = np.random.default_rng(0), [], []
    for _ in range(300):
        truth.append(objects([("Car", 0.0, 20.0, 60, 0)]))
        right = [("Car", 0.0, 20.0, 60, rng.normal(0.5, 0.15))] if rng.random() < 0.7 else []
        wrong = [("Car", 6.0 * i, 45.0, 60, 0.4 * rng.random() ** 3) for i in range(1, 30)]
        found.append(objects(right + wrong))
    frames = prepare(truth, found)
    counts = count_by_unit(frames, [f"drive/{i % 9}" for i in range(300)], "Car", 0)
    whole = counts.average_precision(np.ones((1, 9), dtype=int))[0]
    assert whole == pytest.approx(count(frames, "Car", 0).average_precision(), abs=0.2)


def test_the_bootstrap_interval_contains_the_value_and_a_detector_equals_itself():
    frames, units = random_detections(1)
    values = count_by_unit(frames, units, "Car", 0).average_precision(draw(12))
    low, high = interval(values[1:])
    assert low < values[0] < high and 1 < high - low < 25
    assert interval(values - values) == [0, 0]


def test_drives_and_blocks_hold_the_same_counts():
    frames, units = random_detections(2)
    counts = count_by_unit(frames, units, "Car", 0)
    drives, one = counts.by_drive(), counts.only("drive_3")
    assert len(counts.names) == 12 and len(drives.names) == 4 and len(one.names) == 3
    assert np.array_equal(drives.right.sum(axis=0), counts.right.sum(axis=0))
    assert np.array_equal(drives.false[3], one.false.sum(axis=0)) and drives.total[3] == one.total.sum()


def test_the_test_data_accepts_only_one_set_of_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "RESULTS", tmp_path)
    (tmp_path / "a.pt").write_bytes(b"first")
    study.note("fusion", tmp_path / "a.pt")
    study.note("fusion", tmp_path / "a.pt")
    monkeypatch.setattr(study, "Decoding", lambda: Decoding(lowest=0.2))
    with pytest.raises(SystemExit):
        study.note("fusion", tmp_path / "a.pt")
    monkeypatch.setattr(study, "Decoding", Decoding)
    (tmp_path / "a.pt").write_bytes(b"second")
    with pytest.raises(SystemExit):
        study.note("fusion", tmp_path / "a.pt")
    assert len(json.loads((tmp_path / "test_log.json").read_text())) == 1


def test_camera_failures_are_not_run_for_detectors_without_a_camera():
    assert (
        study.conditions_for("lidar")
        == ["clean", "lasers_32", "lasers_16", "lasers_8"]
        == study.conditions_for("baseline")
    )
    assert len(study.conditions_for("robust")) == len(study.CONDITIONS)


def test_lasers_are_found_from_the_order_of_the_file():
    turn = np.concatenate([np.linspace(0.1, 6.2, 50)] * 64)
    points = np.stack([np.cos(turn), np.sin(turn), np.zeros(len(turn))], axis=1)
    assert np.array_equal(beam_numbers(points), np.arange(64).repeat(50))


def test_compact_points_are_exact_to_a_millimetre(world):
    raw = np.array([[10.0, 0.5, -1.2345, 0.5], [-10, 0, 0, 0.1], [70, 0, 0, 0.1], [10, 30, 0, 0.1]], dtype=np.float32)
    stored = compact_points(raw, kitti.calibration(0), (1242, 375))
    assert len(stored) == 1  # the others are behind the camera, too far away or outside the image
    assert np.abs(stored[0, :3] * STEP - raw[0, :3]).max() <= STEP / 2 + 1e-6
    assert read_points(0).shape[1] == 5 and read_points(0)[:, 4].max() <= 63


def test_a_frame_that_differs_from_its_original_is_left_out_and_the_others_go_on(world, monkeypatch):
    listed, original = kitti.RAW / "converted.txt", convert.compare

    def compare(frame, *rest):
        if frame == 3:
            raise ValueError("frame 3 is different")
        original(frame, *rest)

    monkeypatch.setattr(convert, "compare", compare)
    monkeypatch.setattr("sys.argv", ["convert"])
    kept = {f: (COMPACT / "points" / f"{f:06d}.npy").read_bytes() for f in (3, 4)}
    try:
        convert.main()
        assert "000003" not in listed.read_text().split() and "000011" in listed.read_text().split()
        assert not (COMPACT / "points" / "000003.npy").exists()
    finally:
        monkeypatch.undo()
        convert.convert(3)  # the other tests need it
        listed.unlink()
    assert (COMPACT / "points" / "000003.npy").read_bytes() == kept[3]


def test_fewer_lasers_keep_an_even_part_of_the_points(world):
    whole, half, eighth = (load_scene(0, lasers=n).points for n in (64, 32, 8))
    assert set(half[:, 4]) == {k for k in set(whole[:, 4]) if k % 2 == 0}
    assert 0.05 < len(eighth) / len(whole) < 0.25


def test_baseline_finds_a_car_without_learning():
    rng = np.random.default_rng(0)
    road = np.column_stack([rng.uniform(1, 45, 20000), rng.uniform(-20, 20, 20000), rng.normal(-1.73, 0.01, 20000)])
    side = np.column_stack([rng.uniform(18, 21.9, 600), np.full(600, 3.0), rng.uniform(-1.7, -0.23, 600)])
    back = np.column_stack([np.full(300, 18.0), rng.uniform(3.0, 4.6, 300), rng.uniform(-1.7, -0.23, 300)])
    boxes, kinds, _ = baseline.find(np.concatenate([road, side, back]))
    assert kinds.tolist() == [0]
    assert np.allclose(boxes[0, :6], [19.95, 3.8, -0.98, 3.9, 1.6, 1.5], atol=0.15)
    assert abs(np.sin(boxes[0, 6])) < 0.05


def same_objects(a: np.ndarray, b: np.ndarray) -> bool:
    """Every row of a is in b and the other way round. Objects with equal scores may change their places."""
    near = np.abs(a[:, None] - b[None]).max(axis=2) < 2e-3
    return len(a) == len(b) and near.any(axis=0).all() and near.any(axis=1).all()


def test_study_runs_all_networks_side_by_side_and_continues(world, monkeypatch, tmp_path):
    """The stored detections are the same as those of a single network that looks at one frame after the other."""
    for name, value in (("TEST", tmp_path / "test"), ("RESULTS", tmp_path), ("WEIGHTS", tmp_path)):
        monkeypatch.setattr(study, name, value)
    names = ("clean", "yaw_+3", "lasers_8")
    monkeypatch.setattr(study, "CONDITIONS", {n: study.CONDITIONS[n] for n in names})
    monkeypatch.setattr(study, "frames_of", lambda part: [8, 9, 10, 11] if part == "all" else [8, 11])
    (SCORES / "clean").mkdir(parents=True, exist_ok=True)
    for frame in range(8, 12):
        picture = np.random.default_rng(frame).integers(0, 255, (5, 72, 232), np.uint8)
        np.save(SCORES / "clean" / f"{frame:06d}.npy", picture)
    (tmp_path / "image_network.pt").write_bytes(b"image network")
    monkeypatch.setattr(study, "SCORES", SCORES)
    networks, small = {}, Size(8, 16, 16, 16)
    for i, name in enumerate(("fusion_1", "robust_1")):
        torch.manual_seed(i)
        networks[name] = Detector(small).eval()
        with torch.no_grad():
            networks[name].points.first[0].weight.normal_(0, 0.3)
            networks[name].heat.bias.fill_(-1.0)
            networks[name].heat.weight.mul_(5)
        torch.save({"size": asdict(small), "model": networks[name].state_dict()}, tmp_path / f"{name}.pt")
    with pytest.raises(SystemExit, match="another image network"):
        study.run(list(networks))
    assert not (tmp_path / "test_log.json").exists()  # nothing was looked at yet
    (SCORES / "clean" / "network.txt").write_text(study.checksum(tmp_path / "image_network.pt"))
    assert study.run(list(networks), workers=2)
    for name, model in networks.items():
        for condition in names:
            found = Detections.load(tmp_path / "test" / name / f"{condition}.npz")
            c = study.CONDITIONS[condition]
            plain = detect(model, study.frames_of(c.part), c.painter(), c.lasers)
            assert found.frames == plain.frames and sum(map(len, found.boxes)) > 20
            for i in range(len(found.frames)):
                ours, single = (np.column_stack([d.boxes[i], d.scores[i], d.kinds[i]]) for d in (found, plain))
                assert same_objects(ours, single)
    assert set(json.loads((tmp_path / "test_log.json").read_text())) == {*networks, "image_network"}
    monkeypatch.setattr(study, "load_model", None)
    study.run(list(networks))  # everything is there: nothing is loaded again


def test_the_decision_about_the_test_frames_is_made_once_and_only_counts_files(world, monkeypatch, tmp_path):
    parts, plan = study.thirds(), tmp_path / "test_plan.json"
    assert sorted(f for p in parts.values() for f in p) == sorted(kitti.splits()["test"]) == [8, 9, 10, 11]
    assert parts["A"] == sorted(kitti.study_frames()) == [8, 11]
    assert study.frames_of("all") == [8, 9, 10, 11] or "decision" in json.loads(
        (ROOT / "results/test_plan.json").read_text()
    )
    for module, name, value in (
        (study, "RESULTS", tmp_path),
        (decide_test, "RESULTS", tmp_path),
        (decide_test, "FILE", plan),
    ):
        monkeypatch.setattr(module, name, value)
    plan.write_text(json.dumps({"rule": "as written before"}))
    monkeypatch.setattr(decide_test, "available", lambda frames: [f for f in frames if f != 10])  # part C is incomplete
    monkeypatch.setattr("sys.argv", ["decide_test", "--write"])
    with pytest.raises(SystemExit, match="too early"):  # nothing is trained yet
        decide_test.main()
    monkeypatch.setattr(decide_test, "done", lambda name: 10**6)
    with pytest.raises(SystemExit, match="wait"):
        decide_test.main()
    monkeypatch.setattr("sys.argv", ["decide_test", "--write", "--incomplete"])
    decide_test.main()
    assert json.loads(plan.read_text())["rule"] == "as written before"
    assert study.frames_of("all") == [8, 9, 11] and study.frames_of("third") == [8, 11]
    sealed = json.loads((tmp_path / "before_test.json").read_text())
    assert sealed["results"] == {"test_plan": decide_test.text_checksum(plan)} and "study.py" in sealed["code"]
    left = study.conditions_for("fusion_1")
    assert "yaw_+3" in left and not {"late_100", "late_300", "frozen", "repaired_+3"} & set(left)
    with pytest.raises(SystemExit, match="already"):
        decide_test.main()


def test_a_turned_camera_is_switched_off_where_it_becomes_worse_than_no_camera(monkeypatch):
    def curve(model: str, condition: str, part: str, c: str) -> np.ndarray:
        """40 points without a camera, 50 with a healthy one, 4 less for every degree."""
        angle = float(condition[4:]) if condition.startswith("yaw") else 0.0
        return np.full(2001, 40.0 if condition == "off" else 50.0 - 4 * abs(angle))

    monkeypatch.setattr(camera_off, "curve", curve)
    assert camera_off.better_off_from("fusion", "Car") == {"degrees": 2.5, "interval": [2.5, 2.5], "repeats": [2.5] * 2}


def test_recall_steps_are_counted_like_in_the_average_precision():
    counts = UnitCounts(["a", "b"], np.array([[5, 20], [15, 15]]), np.zeros((2, 2), int), np.array([50, 50]))
    draws = np.array([[1, 1], [2, 0], [0, 2]])  # found: 35, 40 and 30 of 100
    assert interval_check.steps_reached(counts, draws).tolist() == [14, 16, 12]
    # nothing is wrong, so the precision is 1 at every step
    assert counts.average_precision(draws).tolist() == pytest.approx([35, 40, 30])


def test_the_whole_way_from_detections_to_the_result_files(world, monkeypatch, tmp_path):
    """With camera both cars are found, without only one, and with a camera turned by 5 degrees or more none."""
    monkeypatch.setattr(study, "TEST", tmp_path)
    monkeypatch.setattr(measure, "TEST", tmp_path)
    monkeypatch.setattr(study, "RESULTS", tmp_path)
    (tmp_path / "test_plan.json").write_text(
        json.dumps({"decision": {"thirds": ["A", "B", "C"], "left_out": ["late_300"]}})
    )
    models = ["lidar_1", "fusion_1", "robust_1", "lidar_2", "fusion_2", "robust_2"]
    for model in models:
        for condition in study.conditions_for(model):
            found = Detections()
            for frame in range(8, 12):
                boxes = load_scene(frame).boxes[[0] if model.startswith("lidar") else [0, 1]]
                if model.startswith("fusion") and abs(study.CONDITIONS[condition].yaw) >= 5:
                    boxes = boxes[:0]
                found.add(frame, boxes, np.zeros(len(boxes), dtype=int), np.linspace(0.9, 0.8, len(boxes)))
            found.save(tmp_path / model / f"{condition}.npz")
    clean, broken = measure.measure_clean(models), measure.measure_failures(models)
    assert clean["frames"] == 4 and clean["drives"] == 2
    gain = clean["gain_over_lidar"]["fusion"]["Car"]
    # 8 instead of 4 cars; with so few labels the official rule counts one of its 40 steps for every car
    assert gain["points"] == 10 and gain["repeats"] == [10, 10] and gain["interval"][0] > 0
    assert broken["average_precision"]["fusion_1"]["yaw_-5"]["Car"]["3d"] == 0
    point = broken["break_even"]["fusion"]["yaw"]
    assert 3 < point["Car"]["at"] < 5 and point["Car"]["harm_from"] == 5 and point["Cyclist"]["at"] == 0

    # the same without one of the two drives: half of the cars are gone, the angle stays the same
    monkeypatch.setattr(one_drive, "NAME", "Car")
    monkeypatch.setattr(one_drive, "BUSY", " ".join(map(str, kitti.drives()[8][:1])))
    every, rest = measure.tally("lidar_1", "clean", "all").counts["Car"], one_drive.counts("lidar_1", "clean")
    assert rest.total.sum() == every.total.sum() / 2 and len(rest.names) < len(every.names)
    alone = one_drive.without("fusion")
    assert alone["gain"] > 0 and 3 < alone["break_even"] < 5 and alone["harm_from"] == 5
    drawn = one_drive.whole_recordings("fusion")
    assert drawn["gain_interval"][0] > 0 and 3 < drawn["break_even_interval"][0] <= drawn["break_even_interval"][1] < 5

    # on the third of the frames that the broken pictures use: both cars are found with a broken picture and without one
    one = camera_off.against("fusion", "off", "lidar", "clean", "Car")
    assert one["value"] > 0 and one["repeats"] == [one["value"]] * 2 and one["interval"][0] > 0
    assert camera_off.against("lidar", "clean", "fusion", "off", "Car")["value"] == -one["value"]
    assert camera_off.against("fusion", "black", "fusion", "off", "Car")["value"] == 0

    # the same gain again from the script for the development frames, and with the simplified average precision
    found = {m: measure.ready(m, "clean", "all") for m in models}
    again = development.summary(found, study.frames_of("all"), ["1", "2"])
    assert again["recordings"] == 2 and again["classes"]["Car"]["labels"] == 8
    assert again["classes"]["Car"]["gain_fusion"]["repeats"] == gain["repeats"]
    both = interval_check.simplified_ap("fusion", "Car")
    assert both["angle_mean_right_left_repeats"]["official"] == pytest.approx([4, 4, 4, 4, 4], abs=1)
    assert all(3 < angle < 5 for angle in both["angle_mean_right_left_repeats"]["simplified"])
    parts = interval_check.one_recording("fusion")
    assert parts["without_it"]["healthy_camera"] == {"official": 5, "simplified": alone["gain"]}  # 2 more cars: 2 steps
    assert all(3 < angle < 5 for part in parts.values() for angle in part["angle_mean"].values())
    more, _ = interval_check.recall_steps("Car")
    assert more["test_set_with_camera"] > more["test_set_without"] and more["draws_with_more_steps_percent"] == 100

    figures.style()
    figures.turned_camera(broken, tmp_path / "turned.png")
    figures.all_failures(broken, tmp_path / "failures.png")
    assert (tmp_path / "turned.png").stat().st_size > 20_000 < (tmp_path / "failures.png").stat().st_size

    prediction = {"angles": [-10, 10]} | {
        "classes": dict.fromkeys(("Car", "Pedestrian", "Cyclist"), {"break_even": 1.25})
    }
    for name, content in (("test_clean", clean), ("test_failures", broken), ("prediction", prediction)):
        (tmp_path / f"{name}.json").write_text(json.dumps(content))
    camera = json.loads((ROOT / "results/image_network.json").read_text())
    camera["average_precision"]["cyclist"]["0-60 m"] = {"original": 1.0, "fitted": 2.0, "points": 3000}
    camera["known_and_new_drives"]["cyclist"] = {"original": 1.0, "known drives": 4.0, "new drives": 3.0}
    (tmp_path / "image_network.json").write_text(json.dumps(camera))
    parts = {"image network": 200.0, "paint points": 5.0, "sort into cells": 2.0, "detector": 30.0, "boxes": 3.0}
    speed = {"CPU": {"name": "Core i7", "median_ms": 240.4, "percentile_95_ms": 290.0, "stages_median_ms": parts}}
    (tmp_path / "speed.json").write_text(json.dumps({"time": speed}))
    marks = [f"<!-- {name}:{end} -->" for name in fill_readme.TABLES for end in ("START", "END")]
    (tmp_path / "README.md").write_text("# Title\n" + "\n".join(marks) + "\nThe end\n")
    monkeypatch.setattr(fill_readme, "RESULTS", tmp_path)
    monkeypatch.setattr(fill_readme, "README", tmp_path / "README.md")
    fill_readme.main([])
    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    fill_readme.main(["--check"])
    turned = text[text.index("Camera turned to the side") : text.index("My prediction")]
    assert "| the same for every repeat | +10.0, +10.0 | 0.0, 0.0 | 0.0, 0.0 |" in turned
    assert turned.count("| no certain gain | no certain gain |") == 1 and turned.count("| – | – |") == 2
    assert "| LiDAR + camera | 17.5 (17.5, 17.5) | 0.0 (0.0, 0.0) | 0.0 (0.0, 0.0) |" in text
    assert "| cyclist | 3,000 | 1.0 | 2.0 |" in text and "| cyclist | 1.0 | 4.0 | 3.0 |" in text
    assert "| Processor (Core i7) | 240 | 290 | 200 | 30 | 10 |" in text
    assert "0.1 s too old" in text and "0.3 s too old" not in text  # one failure was left out
    assert "+10.0 (" in text and text.startswith("# Title") and text.endswith("The end\n")
    (tmp_path / "README.md").write_text(text.replace("17.5", "18.5"), encoding="utf-8")
    with pytest.raises(SystemExit, match="does not match"):
        fill_readme.main(["--check"])


def test_the_settings_in_the_code_are_the_ones_that_were_chosen():
    """results/settings.json holds every combination that was tried on the development frames."""
    file = ROOT / "results" / "settings.json"
    if not file.exists():
        pytest.skip("nothing was chosen yet")
    chosen = json.loads(file.read_text())
    assert chosen["decoding"]["best"] == asdict(Decoding()) and chosen["rules"]["best"] == asdict(baseline.Rules())


def test_plan_prediction_and_settings_are_as_they_were_before_the_test():
    file = ROOT / "results" / "before_test.json"
    if not file.exists():
        pytest.skip("nothing was decided yet")
    for name, value in json.loads(file.read_text())["results"].items():
        assert decide_test.text_checksum(ROOT / "results" / f"{name}.json") == value, name


def test_the_published_weights_are_the_ones_that_were_tested():
    file = ROOT / "results" / "test_log.json"
    if not file.exists():
        pytest.skip("nothing was tested yet")
    for name, entry in json.loads(file.read_text()).items():
        weights = ROOT / "weights" / f"{name}.pt"
        assert entry["decoding"] == asdict(Decoding())
        assert not weights.exists() or study.checksum(weights) == entry["sha256"], name
