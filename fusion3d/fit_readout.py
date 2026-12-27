"""Fits the last layer of the image network on KITTI and checks whether that was a good idea.

    python -m fusion3d.fit_readout

The labels cost nothing: a LiDAR point inside a labelled 3D box tells what its pixel shows. The new
layer is a logistic regression on the frozen features (845 numbers), fitted on fitting drives only.
The check on development drives compares it with the original answers of the network, which was
trained on everyday photos and knows "person", "bicycle", "car", "bus" and "train".

The detectors later learn from scores of the same fitting drives. The layer is better there than on new
drives, so the detectors would trust the camera too much. Therefore four more layers are fitted, each without
one quarter of the drives; a fitting frame gets its scores from the layer that does not know its drive. The
second check shows how large the difference is.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from . import kitti
from .camera import FEATURES, INPUT, KINDS, QUARTERS, ImageNetwork, look_up, network_image, quarter_of_drive
from .config import DATA, RESULTS, WEIGHTS
from .convert import read_image, read_points
from .dataset import available, in_grid
from .geometry import points_in_box
from .runtime import Runner, runner

PRETRAINED = "https://download.pytorch.org/models/lraspp_mobilenet_v3_large-d234d4ea.pth"  # torchvision, 13 MB
ANSWER = {"Car": 1, "Van": 2, "Truck": 2, "Tram": 2, "Misc": 2, "Pedestrian": 3, "Person_sitting": 3, "Cyclist": 4}


def labelled_points(frame: int) -> tuple[np.ndarray, np.ndarray]:
    """Points (n, 5) of a frame and what they belong to (n,): number in KINDS, or -1 if nobody knows."""
    points, objects, calib = read_points(frame), kitti.labels(frame), kitti.calibration(frame)
    points = points[in_grid(points)]
    answer = np.zeros(len(points), dtype=int)
    pixel = calib.to_pixel(points[:, :3].astype(float))[0]
    for left, top, right, bottom in objects.box2d[objects.name == "DontCare"]:
        answer[(pixel[:, 0] >= left) & (pixel[:, 0] <= right) & (pixel[:, 1] >= top) & (pixel[:, 1] <= bottom)] = -1
    objects = objects[objects.name != "DontCare"]
    for name, box in zip(objects.name, kitti.boxes_to_lidar(objects, calib), strict=True):
        answer[points_in_box(points, box, 0.1) & (points[:, 2] < box[2] - box[5] / 2 + 0.15)] = -1  # road or foot?
        box[2], box[5] = box[2] + 0.1, box[5] - 0.1
        answer[points_in_box(points, box, 0.05)] = ANSWER[name]
    return points, answer


class Both(nn.Module):
    """The image network with its features and its original answers behind each other."""

    def __init__(self, network: ImageNetwork) -> None:
        super().__init__()
        self.network = network

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features, head = self.network.features(image), self.network.head
        original = head.low_classifier(features[:, :40]) + head.high_classifier(features[:, 40:])
        return torch.cat([features, original.softmax(dim=1)], dim=1)


def balanced(answer: np.ndarray, sample: int, rng: np.random.Generator) -> np.ndarray:
    """Rows of some background points and of up to half as many points of every other kind."""
    groups = [np.flatnonzero(answer == k) for k in range(len(KINDS))]
    return np.concatenate([rng.permutation(g)[: sample if k == 0 else sample // 2] for k, g in enumerate(groups)])


def at_points(run: Runner, frame: int, sample: tuple[int, np.random.Generator] | None = None) -> dict[str, np.ndarray]:
    """Features, original scores and answers at the pixels of the LiDAR points of one frame."""
    image = read_image(frame)
    points, answer = labelled_points(frame)
    chosen = balanced(answer, *sample) if sample else np.flatnonzero(answer >= 0)
    pixel = kitti.calibration(frame).to_pixel(points[chosen, :3].astype(float))[0]
    values = look_up(run(network_image(image))[0][0], pixel, image.shape[1::-1])
    return {
        "features": values[:, :FEATURES].astype(np.float16),
        "original": values[:, FEATURES:].astype(np.float16),
        "answer": answer[chosen],
        "distance": np.hypot(points[chosen, 0], points[chosen, 1]),
    }


def join(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def new_scores(layer: nn.Linear, one: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Replaces the features, which need much memory, by the five scores of the fitted layer."""
    with torch.inference_mode():
        fitted = layer(torch.from_numpy(one.pop("features").astype(np.float32))).softmax(dim=1).numpy()
    return one | {"fitted": fitted.astype(np.float16)}


def fit(features: np.ndarray, answer: np.ndarray, rounds: int = 40) -> nn.Linear:
    """Logistic regression; the total weight of a kind grows with the square root of its number of points."""
    x, y = torch.from_numpy(features.astype(np.float32)), torch.from_numpy(answer)
    middle, scale = x.mean(dim=0), x.std(dim=0) + 1e-3
    x.sub_(middle).div_(scale)
    weight = 1 / torch.bincount(y, minlength=len(KINDS)).clamp(min=1).sqrt()
    weight = weight / (weight * torch.bincount(y, minlength=len(KINDS))).sum()
    layer = nn.Linear(FEATURES, len(KINDS))
    nn.init.zeros_(layer.weight)
    optimizer = torch.optim.LBFGS(layer.parameters(), max_iter=20, history_size=10, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        errors = nn.functional.cross_entropy(layer(x), y, reduction="none")
        loss = (errors * weight[y]).sum() + 1e-4 * layer.weight.square().sum()
        loss.backward()
        return loss

    for _ in range(rounds // 10):
        optimizer.step(closure)
    with torch.no_grad():  # build the normalisation into the layer
        layer.bias -= layer.weight @ (middle / scale)
        layer.weight /= scale
    return layer


def compare(data: dict[str, np.ndarray]) -> dict:
    """How well both score sets find the points on people and vehicles (average precision in percent)."""
    voc, own = data["original"].astype(np.float32), data["fitted"].astype(np.float32)
    answer, result = data["answer"], {}
    people = {"original": voc[:, [2, 14, 15]].sum(axis=1), "fitted": own[:, 3] + own[:, 4]}
    vehicles = {"original": voc[:, [6, 7, 19]].sum(axis=1), "fitted": own[:, 1] + own[:, 2]}
    for title, scores, wanted in (
        ("person or cyclist", people, answer >= 3),
        ("vehicle", vehicles, (answer == 1) | (answer == 2)),
        ("person, not cyclist", {"original": voc[:, 15], "fitted": own[:, 3]}, answer == 3),
        ("cyclist", {"original": voc[:, 2] + voc[:, 14], "fitted": own[:, 4]}, answer == 4),
    ):
        for near, far in ((0, 60), (0, 20), (20, 35), (35, 60)):
            use = (data["distance"] >= near) & (data["distance"] < far)
            if wanted[use].sum() >= 20:
                result.setdefault(title, {})[f"{near}-{far} m"] = {
                    k: round(100 * float(average_precision_score(wanted[use], v[use])), 1) for k, v in scores.items()
                } | {"points": int(wanted[use].sum())}
    return result


def without_each_quarter(data: dict[str, np.ndarray]) -> list[nn.Linear]:
    """Layer i is fitted on all points except those of the drives of quarter i."""
    rows = [data["quarter"] != q for q in range(QUARTERS)]
    return [fit(data["features"][r], data["answer"][r]) for r in rows]


def known_and_new_drives(data: dict[str, np.ndarray], layer: nn.Linear, held_out: list[nn.Linear]) -> dict:
    """Average precision of the same points with the layer that was fitted on their drives, and with the one that was
    not. "original" is the network before the fit. These points are a selection, see balanced(). Average precision
    depends on the share of background, so only compare these numbers with each other, not with those of the
    development drives, where every point counts."""
    result: dict = {}
    for title in ("known drives", "new drives"):
        parts = []
        for q, other in enumerate(held_out):
            own = {k: v[data["quarter"] == q] for k, v in data.items()}
            parts.append(new_scores(layer if title == "known drives" else other, own))
        for kind, reach in compare(join(parts)).items():
            values = result.setdefault(kind, {"original": reach["0-60 m"]["original"]})
            values[title] = reach["0-60 m"]["fitted"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=1200, help="at most so many fitting frames")
    parser.add_argument("--sample", type=int, default=160, help="background points per fitting frame")
    parser.add_argument("--pretrained", type=Path, default=DATA / "weights" / "lraspp_mobilenet_v3_large-d234d4ea.pth")
    parser.add_argument("--try-only", action="store_true", help="print the comparison, write nothing")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if not args.pretrained.exists():
        torch.hub.load_state_dict_from_url(PRETRAINED, args.pretrained.parent, check_hash=True, weights_only=True)
    network = ImageNetwork(args.pretrained).eval().requires_grad_(False)
    fitting, development = available(kitti.splits()["fit"]), available(kitti.splits()["dev"])[:120]
    chosen = np.linspace(0, len(fitting) - 1, min(args.frames, len(fitting))).round().astype(int)
    fitting = [fitting[i] for i in chosen]  # evenly spread over all drives
    run, rng = runner(Both(network), (1, 3, *INPUT)), np.random.default_rng(0)
    drives = kitti.drives()
    parts = [at_points(run, f, (args.sample, rng)) for f in fitting]
    for f, part in zip(fitting, parts, strict=True):
        part["quarter"] = np.full(len(part["answer"]), quarter_of_drive()[drives[f][0]])
    data = join(parts)
    del parts
    layer, held_out = fit(data["features"], data["answer"]), without_each_quarter(data)
    print(
        f"{len(data['answer'])} points of {len(fitting)} frames:",
        dict(zip(KINDS, np.bincount(data["answer"]).tolist(), strict=True)),
    )
    result = {
        "fitting_frames": len(fitting),
        "development_frames": len(development),
        "average_precision": compare(join([new_scores(layer, at_points(run, f)) for f in development])),
        "known_and_new_drives": known_and_new_drives(data, layer, held_out),
    }
    print(json.dumps(result, indent=1))
    if args.try_only:
        return
    with torch.no_grad():
        network.readout.weight.copy_(layer.weight[:, :, None, None])
        network.readout.bias.copy_(layer.bias)
        network.held_out.weight.copy_(torch.cat([one.weight for one in held_out])[:, :, None, None])
        network.held_out.bias.copy_(torch.cat([one.bias for one in held_out]))
    WEIGHTS.mkdir(exist_ok=True)
    torch.save(network.state_dict(), WEIGHTS / "image_network.pt")
    (RESULTS / "image_network.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
