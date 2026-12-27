"""How wrong the answers of the network are."""

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import binary_cross_entropy_with_logits, logsigmoid

from .geometry import paired_iou
from .targets import SHAPE, SIDE, Targets, decode_boxes


def heat_loss(answer: Tensor, wanted: Tensor, mask: Tensor, objects: int) -> Tensor:
    """Focal loss with less punishment close to a centre (CornerNet, CenterNet).

    Almost all cells are empty. The factors make easy cells count little, so that the few hard and
    the few filled cells decide what is learned.
    """
    p = answer.sigmoid()
    centre = wanted == 1
    right = -((1 - p) ** 2) * logsigmoid(answer) * centre
    wrong = -((1 - wanted) ** 4) * p**2 * logsigmoid(-answer) * ~centre
    return ((right + wrong) * mask).sum() / max(objects, 1)


def overlap_loss(got: Tensor, wanted: Tensor, boxes: Tensor) -> Tensor:
    """1 - overlap in 3D of every predicted box with its label, plus a punishment for the distance of
    the centres (DIoU). Both boxes are turned like the label, then the overlap is a simple product."""
    centre = torch.stack(
        [(got[:, 0] - wanted[:, 0]) * SIDE, (got[:, 1] - wanted[:, 1]) * SIDE, got[:, 2] - wanted[:, 2]], dim=1
    )
    c, s = boxes[:, 6].cos(), boxes[:, 6].sin()
    centre = torch.stack(
        [c * centre[:, 0] + s * centre[:, 1], c * centre[:, 1] - s * centre[:, 0], centre[:, 2]], dim=1
    )
    size, label = got[:, 3:6].clamp(-3, 3).exp(), boxes[:, 3:6]
    low, high = torch.minimum(centre - size / 2, -label / 2), torch.maximum(centre + size / 2, label / 2)
    shared = (
        (torch.minimum(centre + size / 2, label / 2) - torch.maximum(centre - size / 2, -label / 2))
        .clamp(min=0)
        .prod(dim=1)
    )
    overlap = shared / (size.prod(dim=1) + label.prod(dim=1) - shared)
    return 1 - overlap + centre.square().sum(dim=1) / (high - low).square().sum(dim=1)


def total_loss(heat: Tensor, box: Tensor, targets: list[Targets]) -> tuple[Tensor, dict[str, float]]:
    """Loss of a batch and its parts for the log."""
    objects = sum(t.objects for t in targets)
    loss_heat = heat_loss(
        heat,
        torch.from_numpy(np.stack([t.heat for t in targets])),
        torch.from_numpy(np.stack([t.mask for t in targets])),
        objects,
    )
    cell = np.concatenate([t.cell for t in targets])
    if not len(cell):
        return loss_heat + 0 * box.sum(), {"heat": loss_heat.item()}
    frame = np.concatenate([np.full(len(t.cell), i) for i, t in enumerate(targets)])
    weight = torch.from_numpy(np.concatenate([t.weight for t in targets]))
    weight = weight / weight.sum()
    wanted = torch.from_numpy(np.concatenate([t.values for t in targets]))
    row = np.concatenate([t.cell // SHAPE[1] - t.corner[0] for t in targets])
    column = np.concatenate([t.cell % SHAPE[1] - t.corner[1] for t in targets])
    got = box[torch.from_numpy(frame), :, torch.from_numpy(row), torch.from_numpy(column)]
    error = ((got[:, :10] - wanted).abs() * weight[:, None]).sum(dim=0)
    place, size, turn = error[:3].sum(), error[3:6].sum(), error[6:8].sum() + 0.2 * error[8:10].sum()
    boxes = np.concatenate([t.boxes for t in targets])
    apart = (overlap_loss(got, wanted, torch.from_numpy(boxes.astype(np.float32))) * weight).sum()
    overlap = paired_iou(decode_boxes(got.detach().numpy(), cell), boxes)[1]
    fit = (
        binary_cross_entropy_with_logits(got[:, 10], torch.from_numpy(overlap.astype(np.float32)), reduction="none")
        * weight
    ).sum()
    loss = loss_heat + place + size + turn + 2 * apart + fit
    centre = weight == weight.max()
    parts = {"heat": loss_heat, "place": place, "size": size, "turn": turn, "apart": apart, "fit": fit}
    return loss, {k: v.item() for k, v in parts.items()} | {"overlap": float(overlap[centre.numpy()].mean())}
