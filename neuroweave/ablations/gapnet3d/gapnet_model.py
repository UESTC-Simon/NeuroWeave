"""Native-grid 3D residual classifier and directed-affinity augmentation."""

from contextlib import nullcontext

import numpy as np
import torch
from torch import nn

# Stored GRN3 channels are X, Z, Y at offsets +1 then +10 on the native XYZ grid.
AXES = (0, 2, 1, 0, 2, 1)
OFFSETS = (1, 1, 1, 10, 10, 10)


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv3d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv3d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
        )
        self.activation = nn.SiLU()

    def forward(self, x):
        return self.activation(x + self.branch(x))


class GapNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        previous = 10
        for width, depth in ((24, 1), (48, 1), (96, 2), (160, 2)):
            layers.extend([
                nn.Conv3d(previous, width, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, width), nn.SiLU(),
                *(Residual(width) for _ in range(depth)),
            ])
            previous = width
        self.encoder = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Linear(320, 128), nn.SiLU(), nn.Linear(128, 1))

    def forward(self, x):
        h = self.encoder(x)
        return self.classifier(torch.cat((h.mean((2, 3, 4)), h.amax((2, 3, 4))), dim=1))[:, 0]


def pack(data, indices, device):
    em, aff, masks = [torch.from_numpy(v[indices]).to(device) for v in data]
    return torch.cat((em[:, None].float().div_(255), aff.float(),
                      (masks[:, None] == torch.tensor([1, 2, 4], device=device)[None, :, None, None, None]).float()), dim=1)


def exchange(x):
    return x[:, (0, 1, 2, 3, 4, 5, 6, 8, 7, 9)]


def reflect(x, axis):
    dim = axis + 2
    original = torch.flip(x, (dim,))
    transformed = original.clone()
    for channel, (edge_axis, steps) in enumerate(zip(AXES, OFFSETS), start=1):
        if axis == edge_axis:
            target = transformed[:, channel:channel+1]
            target.zero_()
            if steps < x.shape[dim]:
                target.narrow(dim, 0, x.shape[dim]-steps).copy_(
                    original[:, channel:channel+1].narrow(dim, steps, x.shape[dim]-steps))
    return transformed


def rotate(x, turns):
    if turns == 0:
        return x
    if turns == 2:
        return reflect(reflect(x, 0), 1)
    transposed = x.transpose(2, 3)[:, (0, 3, 2, 1, 6, 5, 4, 7, 8, 9)]
    return reflect(transposed, 0 if turns == 1 else 1)


def augment(x, rng):
    x = rotate(x, int(rng.integers(4)))
    for axis in np.flatnonzero(rng.integers(2, size=3)):
        x = reflect(x, int(axis))
    return exchange(x) if rng.integers(2) else x


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


@torch.inference_mode()
def tta(model, x):
    total = 0
    for axis in (None, 0, 1, 2):
        view = x if axis is None else reflect(x, axis)
        values = torch.cat((view, exchange(view))).contiguous(memory_format=torch.channels_last_3d)
        with autocast(x.device):
            forward, reverse = model(values).float().sigmoid().chunk(2)
        total = total + (forward + reverse) * 0.5
    return total * 0.25
