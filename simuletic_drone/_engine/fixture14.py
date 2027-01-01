# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Optional Simuletic fixture verifier. It estimates physical attachment, never requires motion."""

import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

SZ = 64
US = (np.arange(SZ, dtype="float32") + 0.5 - SZ * 0.5) / SZ
VS = (np.arange(SZ, dtype="float32") + 0.5 - SZ * 0.31) / SZ


def patches(gray, b):
    if not len(b):
        return np.zeros((0, SZ, SZ), np.uint8)
    x, y, w, h = np.asarray(b, np.float32)[:, :4].T
    width = np.maximum.reduce([w * 3.35, h * 3.2, np.full_like(x, 32)])
    xx = x[:, None] + width[:, None] * US[None, :]
    yy = y[:, None] + width[:, None] * VS[None, :]
    X = np.broadcast_to(xx[:, None, :], (len(b), SZ, SZ)).reshape(-1, SZ).copy()
    Y = np.broadcast_to(yy[:, :, None], (len(b), SZ, SZ)).reshape(-1, SZ).copy()
    return cv2.remap(
        gray, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).reshape(-1, SZ, SZ)


class FixtureNet(nn.Module):
    def __init__(self, width=12):
        super().__init__()
        layers = []
        for i, c in enumerate([width, 2 * width, 3 * width, 4 * width]):
            prev = 1 if i == 0 else i * width
            layers.extend(
                [
                    nn.Conv2d(
                        prev,
                        c,
                        5 if i == 0 else 3,
                        stride=2,
                        padding=2 if i == 0 else 1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(c),
                    nn.SiLU(),
                    nn.Conv2d(c, c, 3, padding=1, bias=False),
                    nn.BatchNorm2d(c),
                    nn.SiLU(),
                ]
            )
        self.core = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.19), nn.Linear(16 * 4 * width, 1)
        )

    def forward(self, x):
        y = x.float().reshape(-1, 1, SZ, SZ)
        s, m = torch.var_mean(y, dim=(2, 3), unbiased=False, keepdim=True)
        z = (y - m) * torch.rsqrt(s + 9.0)
        return self.head(self.core(z.clamp(-4.0, 4.0)))[:, 0]


class Inspect:
    def __init__(self, paths):
        self.models = []
        for f in paths:
            model = FixtureNet()
            model.load_state_dict(load_file(str(f)))
            self.models.append(model.eval())

    @torch.inference_mode()
    def inspect(self, x):
        if not len(x):
            return np.empty((0, len(self.models)), float)
        a = torch.from_numpy(x)
        v = torch.cat([a, a.flip(-1)], 0)
        return np.stack([m(v).reshape(2, -1).mean(0).numpy() for m in self.models], 1)
