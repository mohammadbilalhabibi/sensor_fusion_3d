"""Writes the tables of README.md from the measured numbers in results/*.json.

    python -m scripts.fill_readme            fills in the tables
    python -m scripts.fill_readme --check    fails if the README and the results do not agree (used by the CI)

A table stands between the lines <!-- NAME:START --> and <!-- NAME:END -->.
"""

import argparse
import json
import re
import sys

from fusion3d.config import CLASSES, RESULTS, ROOT
from fusion3d.study import BROKEN, LASERS, SHIFT

README = ROOT / "README.md"
TITLES = {
    "baseline": "Rules, nothing learned",
    "lidar": "LiDAR only",
    "fusion": "LiDAR + camera",
    "robust": "LiDAR + camera, trained with failures",
}
COMPLETE = {  # measured on the complete test split
    "clean": "nothing is broken",
    "off": "camera switched off",
    "yaw_+3": "camera turned by 3° to the left or right (mean)",
    "repaired_+3": "the same, angle corrected by the check",
    "repaired_+0": "nothing is broken, angle corrected by the check",
}
THIRD = {  # measured on every third frame
    "clean_third": "nothing is broken",
    "late_100": "picture 0.1 s too old",
    "late_300": "picture 0.3 s too old",
    "frozen": "picture stands still (mostly 1 s old)",
    "black": "black picture",
    "noise": "only noise",
    "blurred": "out of focus",
    "dark": "1/16 of the light",
    "bright": "16 times the light",
}


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def signed(value: float) -> str:
    text = f"{value:+.1f}".replace("-", "−")
    return "0.0" if text[1:] == "0.0" else text


def between(low_high: list[float]) -> str:
    return " to ".join(signed(v) for v in low_high)


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---", *["---:"] * (len(head) - 1)], *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def repeats_of(variant: str, values: dict) -> list[str]:
    return sorted(m for m in values if m == variant or re.fullmatch(rf"{variant}_\d", m))


def clean_table() -> str:
    """AP (3D, moderate) of every detector: mean of the repeats, and every repeat in brackets. measure.py keeps only
    complete repeats, so all rows are means over the same ones."""
    ap, rows = load("test_clean")["average_precision"], []
    for variant, title in TITLES.items():
        models, cells = repeats_of(variant, ap), []
        for c in CLASSES:
            values = [ap[m]["3d"][c]["moderate"] for m in models]
            single = f" ({', '.join(f'{v:.1f}' for v in values)})" if len(values) > 1 else ""
            cells.append(f"{sum(values) / len(values):.1f}{single}" if values else "")
        rows.append([title, *cells])
    return table(["3D average precision in %", *CLASSES], rows)


def angle(value: float | None, largest: float) -> str:
    """An angle; None and values at the end of what was measured become "more than"."""
    return f"more than {largest:g}°" if value is None or value >= largest else f"{value:.1f}°"


def break_even_table() -> str:
    """The answer to the question of the project."""
    failures, prediction = load("test_failures")["break_even"]["fusion"]["yaw"], load("prediction")
    clean = load("test_clean")["gain_over_lidar"]["fusion"]
    # certain: the interval of the mean is above zero, and no single repeat shows a loss
    certain = {c: clean[c]["interval"][0] > 0 and min(clean[c]["repeats"]) > 0 for c in CLASSES}

    rows = [
        [
            "Gain with a healthy camera",
            *(f"{signed(clean[c]['points'])} ({between(clean[c]['interval'])})" for c in CLASSES),
        ],
        ["the same for every repeat", *(", ".join(signed(v) for v in clean[c]["repeats"]) for c in CLASSES)],
    ]
    row = ["**Angle error at which the gain is gone** (from the mean gain of left and right)"]
    for c in CLASSES:
        f = failures[c]
        low, high = (angle(v, f["largest_measured"]) for v in f["interval"])
        at = f"**{angle(f['at'], f['largest_measured'])}** ({low} to {high})"
        row.append(at if certain[c] else "no certain gain")
    rows.append(row)

    def every(key: str) -> list[str]:
        most = max(failures[c]["largest_measured"] for c in CLASSES)
        words = {c: ["no gain" if v == 0 else angle(v, most) for v in failures[c][key]] for c in CLASSES}
        return [", ".join(words[c]) if certain[c] else "–" for c in CLASSES]

    rows.append(["the same for every repeat", *every("repeats")])
    rows.append(["the same for a turn to the right and to the left", *every("directions")])
    harm = [failures[c]["harm_from"] for c in CLASSES]
    rows.append(
        [
            "**Angle from which on the camera harms in every repeat** (95 %, mean of left and right)",
            *("not found" if h is None else f"**{h:g}°**" for h in harm),
        ]
    )
    largest = prediction["angles"][-1]
    rows.append(
        ["My prediction before the test", *(angle(prediction["classes"][c]["break_even"], largest) for c in CLASSES)]
    )
    return table(["Camera turned to the side", *CLASSES], rows)


def failure_table() -> str:
    """Difference to the LiDAR-only detector for every kind of failure."""
    failures = load("test_failures")
    gain, frames = failures["gain_over_lidar"], failures["frames"]
    third = dict(THIRD)
    third |= {f"shift_{m:+g}": f"camera {100 * m:.0f} cm to the left or right (mean)" for m in SHIFT}
    third |= {f"lasers_{n}": f"both detectors with {n} instead of 64 lasers" for n in LASERS}
    rows = []
    for key, title in {"all": "", **COMPLETE, "third": "", **third}.items():
        if key in frames:
            rows.append([f"**{frames[key]:,} test frames**", *[""] * 2 * len(CLASSES)])
            continue
        if key not in gain["fusion"]:  # left out, see results/test_plan.json
            continue
        seen = " †" if key in BROKEN or key.startswith("lasers") else ""
        cells = []
        for variant in ("fusion", "robust"):
            for c in CLASSES:
                both = [gain[variant][k][c]["points"] for k in {key, key.replace("+", "-")} if k in gain[variant]]
                cells.append(signed(sum(both) / len(both)))
        rows.append([title + seen, *cells])
    short = {"Car": "Car", "Pedestrian": "Ped.", "Cyclist": "Cyc."}
    head = [f"{short[c]}{mark}" for mark in ("", " (trained with failures)") for c in CLASSES]
    note = (
        "† The detector that was trained with failures never saw this kind of failure. In its training the camera was "
        "off in 20 % of the frames, and in 30 % it was turned to the side by up to 5° (in half of these cases by less "
        "than 1°), tilted by about 0.3° and moved by about 10 cm at the same time. "
        "The other detector learned only with a healthy camera. Both continued from the LiDAR-only network, for which "
        "the camera is always off. No detector was trained with fewer than 64 lasers."
    )
    return table(["Gain or loss compared with LiDAR alone, in points", *head], rows) + "\n\n" + note


def new_drives_table() -> str:
    """The camera scores on drives that the image network never saw: before and after the fit of its last layer."""
    rows = [
        [title, f"{v['0-60 m']['points']:,}", f"{v['0-60 m']['original']:.1f}", f"{v['0-60 m']['fitted']:.1f}"]
        for title, v in load("image_network")["average_precision"].items()
    ]
    return table(["Average precision in %, all points", "Points of this kind", "Before the fit", "After the fit"], rows)


def held_out_table() -> str:
    """The same points with a layer that was fitted on their drive and with one that was not. The numbers cannot be
    compared with new_drives_table, because only a part of the background was counted."""
    columns = ("original", "known drives", "new drives")
    rows = [
        [title, *(f"{v[c]:.1f}" for c in columns)] for title, v in load("image_network")["known_and_new_drives"].items()
    ]
    head = [
        "Average precision in %, chosen points",
        "Before the fit",
        "Layer knows the drive",
        "Layer does not know it",
    ]
    return table(head, rows)


PUBLISHED = {  # 3D AP (moderate, 11 recall points), model table of https://github.com/open-mmlab/OpenPCDet
    "SECOND, trained by OpenPCDet": (78.62, 52.98, 67.15),
    "PointPillars, trained by OpenPCDet": (77.28, 52.29, 62.68),
}


def published_table() -> str:
    """This project next to two known LiDAR detectors, with the older counting rule that their tables use."""
    ap, rows = load("test_clean")["average_precision_11_points"], []
    for variant in ("lidar", "fusion"):
        models = repeats_of(variant, ap)
        means = [sum(ap[m][c] for m in models) / len(models) for c in CLASSES]
        rows.append([f"This project, {TITLES[variant]}", *(f"{v:.1f}" for v in means)])
    rows += [[name, *(f"{v:.1f}" for v in values)] for name, values in PUBLISHED.items()]
    return table(["3D average precision in %, 11 recall points", *CLASSES], rows)


def speed_table() -> str:
    """Milliseconds per frame of the complete way and of its parts."""
    speed = load("speed")["time"]
    kinds, rows = {"GPU.0": "Graphics unit in the processor", "CPU": "Processor"}, []
    for device in (d for d in kinds if d in speed):
        one, stage = speed[device], speed[device]["stages_median_ms"]
        rest = sum(v for name, v in stage.items() if name not in ("image network", "detector"))
        values = (one["median_ms"], one["percentile_95_ms"], stage["image network"], stage["detector"], rest)
        name = " ".join(re.sub(r"\((R|TM|iGPU)\)|@.*|\d+th Gen|Intel|Graphics", "", one["name"]).split())
        rows.append([f"{kinds[device]} ({name})", *(f"{v:.0f}" for v in values)])
    head = ["Milliseconds per frame", "Median", "95 % are faster than", "Image network", "Detector", "Everything else"]
    return table(head, rows)


TABLES = {
    "CLEAN": clean_table,
    "BREAK_EVEN": break_even_table,
    "FAILURES": failure_table,
    "NEW_DRIVES": new_drives_table,
    "HELD_OUT": held_out_table,
    "PUBLISHED": published_table,
    "SPEED": speed_table,
}


def filled(text: str) -> str:
    for name, make in TABLES.items():
        start, end = f"<!-- {name}:START -->", f"<!-- {name}:END -->"
        if text.count(start) != 1 or text.count(end) != 1:
            raise SystemExit(f"README.md needs the lines {start} and {end} exactly once")
        before, rest = text.split(start)
        text = f"{before}{start}\n{make()}\n{end}{rest.split(end)[1]}"
    return text


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(arguments)
    now = README.read_text(encoding="utf-8")
    wanted = filled(now)
    if args.check:
        if now != wanted:
            sys.exit("README.md does not match results/*.json, run: python -m scripts.fill_readme")
        print("the tables in README.md match the results")
        return
    README.write_text(wanted, encoding="utf-8")


if __name__ == "__main__":
    main()
