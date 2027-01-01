# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Compact CNN and numerical ranking head for motion proposals at source scale."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .native4 import features


def dense(i, j):
    return nn.Sequential(nn.Linear(i, j), nn.SiLU(), nn.Dropout(0.13))


def conv(i, j, stride=1):
    return nn.Sequential(
        nn.Conv2d(i, j, 3, stride, 1, bias=False), nn.BatchNorm2d(j), nn.SiLU()
    )


class Head(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.mlp = nn.Sequential(dense(33, 64), dense(64, 40))
        self.register_buffer("mean", torch.zeros(33))
        self.register_buffer("dev", torch.ones(33))
        if mode != "stats":
            self.img = nn.Sequential(
                conv(6, 16, 2),
                conv(16, 24),
                conv(24, 32, 2),
                conv(32, 40),
                conv(40, 56, 2),
                conv(56, 64),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
        self.mix = nn.Sequential(
            dense(40 if mode == "stats" else 104, 40), nn.Linear(40, 1)
        )

    def forward(self, ft, pix=None):
        feat = self.mlp(((ft - self.mean) / self.dev).clamp(-5, 5))
        if self.mode != "stats":
            im = pix.permute(0, 3, 1, 2).float()
            a, b, c = im.split(1, 1)
            dif = (a - b) / 36.0
            now = (a - c) / 36.0
            smooth = F.avg_pool2d(a, 5, 1, 2, count_include_pad=False)
            planes = torch.cat([(im - 130.0) / 69.0, dif, now, (a - smooth) / 18.0], 1)
            z = self.img(
                planes.clamp(-4, 4).contiguous(memory_format=torch.channels_last)
            )
            feat = torch.cat([feat, z], 1)
        return self.mix(feat).flatten()


def load(path, mode, device):
    from safetensors.torch import load_file

    m = Head(mode)
    m.load_state_dict(load_file(str(path)))
    return m.to(device, memory_format=torch.channels_last).eval()


@torch.inference_mode()
def score(net, rows, pics, device):
    if not len(rows):
        return np.empty(0)
    f = features(np.array(rows, "float32"))
    return (
        net(
            torch.from_numpy(f).to(device),
            torch.as_tensor(np.asarray(pics), device=device),
        )
        .cpu()
        .numpy()
    )
