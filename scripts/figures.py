"""Draws the charts of the README from results/*.json.

python -m scripts.figures
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fusion3d.config import CLASSES, RESULTS, ROOT  # noqa: E402
from fusion3d.study import CONDITIONS, YAW  # noqa: E402

DOCS = ROOT / "docs"
SURFACE, INK, SOFT, HAIR = "#ffffff", "#191919", "#666666", "#e2e2e2"
COLOUR = {"lidar": "#257de0", "fusion": "#f47230", "robust": "#00b894"}  # stay the same in every chart
NAME = {"lidar": "LiDAR only", "fusion": "LiDAR + camera", "robust": "LiDAR + camera, trained with failures"}
MARK = {"lidar": "s", "fusion": "o", "robust": "D"}


def load(name: str, folder: Path = RESULTS) -> dict:
    return json.loads((folder / f"{name}.json").read_text())


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": INK,
            "axes.labelcolor": SOFT,
            "axes.edgecolor": HAIR,
            "axes.facecolor": SURFACE,
            "figure.facecolor": SURFACE,
            "xtick.color": SOFT,
            "ytick.color": SOFT,
            "axes.grid": True,
            "grid.color": HAIR,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )


def curve(gain: dict, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Angles, gain in points, the interval (2, n) and the single repeats (repeats, n) for one class."""
    angles = np.array([-a for a in reversed(YAW)] + [0.0] + list(YAW))
    rows = [gain[f"yaw_{a:+g}" if a else "clean"][name] for a in angles]
    values = np.array([r["points"] for r in rows])
    return angles, values, np.array([r["interval"] for r in rows]).T, np.array([r["repeats"] for r in rows]).T


def turned_camera(failures: dict, path: Path) -> None:
    """The main result: gain of the camera against its angle error, one column per class. The upper row shows
    the small angles larger, because there the gain is used up."""
    figure, rows = plt.subplots(2, 3, figsize=(11, 7.4), sharey="row")
    gain = failures["gain_over_lidar"]
    for (i, panel), name in zip(enumerate(rows.flat), CLASSES * 2, strict=True):
        panel.axhline(0, color=SOFT, linewidth=1.5, linestyle=(0, (4, 2.7)), zorder=2, label="LiDAR alone")
        for variant in ("robust", "fusion"):
            angles, values, (low, high), single = curve(gain[variant], name)
            panel.fill_between(angles, low, high, color=COLOUR[variant], alpha=0.13, linewidth=0)
            for one in single if len(single) > 1 else []:
                panel.plot(angles, one, color=COLOUR[variant], linewidth=0.8, alpha=0.6)
            panel.plot(angles, values, color=COLOUR[variant], linewidth=2, label=NAME[variant], zorder=3)
            look = {"marker": MARK[variant], "color": COLOUR[variant], "edgecolor": SURFACE, "linewidth": 0.7}
            panel.scatter(angles, values, s=20, zorder=4, **look)
        if i < 3:
            panel.set_title(f"{name}s, up to 3°", loc="left", fontsize=11.5, color=INK)
            panel.set_xlim(-3.15, 3.15)
            panel.set_ylim(-9, 9)
            panel.set_xticks(range(-3, 4), ["−3", "−2", "−1", "0", "1", "2", "3"])
        else:
            panel.set_title(f"{name}s, all angles", loc="left", fontsize=11.5, color=INK)
            panel.set_xticks([-10, -7.5, -5, -2.5, 0, 2.5, 5, 7.5, 10], ["−10", "", "−5", "", "0", "", "5", "", "10"])
        panel.set_xlabel("← left    angle error in degrees    right →", fontsize=9.5)
    for first in rows[:, 0]:
        first.set_ylabel("gain over LiDAR alone, in AP points")
    handles, labels = rows[0, 0].get_legend_handles_labels()
    figure.legend(handles[::-1], labels[::-1], loc="upper left", ncols=3, frameon=False, bbox_to_anchor=(0.055, 1.0))
    figure.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.8)
    figure.savefig(path, dpi=150)
    plt.close(figure)


FAILURES = {
    "clean": "nothing broken",
    "off": "camera off",
    "yaw": "camera turned by 3°",
    "repaired": "turned by 3°, corrected",
    "clean_third": "nothing broken",
    "shift": "camera moved by 20 cm",
    "late_100": "picture 0.1 s old",
    "late_300": "picture 0.3 s old",
    "frozen": "picture frozen",
    "blurred": "out of focus",
    "dark": "very dark",
    "bright": "overexposed",
    "black": "black picture",
    "noise": "only noise",
}


def row(failures: dict, variant: str, key: str, name: str) -> tuple[float, float, float]:
    """Gain and its interval for one failure; for a turned or moved camera the mean of both directions."""
    gain, size = failures["gain_over_lidar"][variant], {"yaw": 3, "repaired": 3, "shift": 0.2}
    if key not in size:
        return gain[key][name]["points"], *gain[key][name]["interval"]
    both = [gain[f"{key}_{side * size[key]:+g}"][name] for side in (1, -1)]
    if key == "repaired":  # the interval of the mean is not calculated; the outer ends of both are a little too wide
        low, high = min(b["interval"][0] for b in both), max(b["interval"][1] for b in both)
    else:
        entry = failures["break_even"][variant][key][name]
        low, high = entry["gain_interval"][entry["errors"].index(size[key])]
    return float(np.mean([b["points"] for b in both])), low, high


def all_failures(failures: dict, path: Path) -> None:
    """Every failure of the camera as one row: where the detector ends compared with LiDAR alone.
    Rows with a star are measured on every third frame."""
    figure, panels = plt.subplots(1, 3, figsize=(11, 5.2), sharey=True, sharex=True)
    there = {re.sub(r"_[+-].*", "", key) for key in failures["gain_over_lidar"]["fusion"]}  # some may be left out
    parts = {re.sub(r"_[+-].*", "", key): condition.part for key, condition in CONDITIONS.items()}
    star = {key: " *" if parts.get(key, "third") == "third" else "" for key in FAILURES}
    names = {key: title + star[key] for key, title in FAILURES.items() if key in there}
    rows = np.arange(len(names))[::-1]
    for panel, name in zip(panels, CLASSES, strict=True):
        panel.axvline(0, color=SOFT, linewidth=1.5, linestyle=(0, (4, 2.7)), zorder=2, label="LiDAR alone")
        for variant, lift in (("fusion", 0.17), ("robust", -0.17)):
            values, low, high = np.array([row(failures, variant, key, name) for key in names]).T
            panel.hlines(rows + lift, low, high, color=COLOUR[variant], linewidth=2, alpha=0.45)
            look = {"marker": MARK[variant], "color": COLOUR[variant], "edgecolor": SURFACE, "linewidth": 1.2}
            panel.scatter(values, rows + lift, s=44, zorder=4, label=NAME[variant], **look)
        panel.set_title(name + "s", loc="left", fontsize=11.5, color=INK)
        panel.set_yticks(rows, names.values())
        panel.tick_params(axis="y", labelcolor=INK)
        panel.grid(axis="y", visible=False)
        panel.set_xlabel("gain or loss, in AP points")
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper left", ncols=3, frameon=False, bbox_to_anchor=(0.12, 1.0))
    note = f'* measured on every third test frame ({failures["frames"]["third"]:,}), compare with "nothing broken *"'
    figure.text(0.99, 0.012, note, ha="right", fontsize=9, color=SOFT)
    figure.tight_layout(rect=(0, 0.03, 1, 0.94))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    style()
    failures = load("test_failures")
    turned_camera(failures, DOCS / "turned_camera.png")
    all_failures(failures, DOCS / "all_failures.png")
    print("written:", *sorted(p.name for p in DOCS.glob("*.png")))


if __name__ == "__main__":
    main()
