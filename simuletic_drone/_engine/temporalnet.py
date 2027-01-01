# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Simuletic small moving-object proposals. Only current and past visible-light frames."""

import cv2
import torch
from torch import nn
from torch.nn import functional as F


def unit(a, b, s=1, k=3, d=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, s, k // 2 * d, dilation=d, bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class Block(nn.Module):
    def __init__(self, width, d=1):
        super().__init__()
        self.conv = nn.Sequential(
            unit(width, width, d=d),
            nn.Conv2d(width, width, 3, 1, 1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, x):
        return F.silu(x + self.conv(x))


class MotionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.halfres = nn.Sequential(unit(5, 16, s=2, k=5), unit(16, 24), Block(24))
        self.lowres = nn.Sequential(unit(24, 40, s=2), Block(40), Block(40))
        self.wide = nn.Sequential(
            unit(40, 64, s=2), Block(64), Block(64), unit(64, 32, k=1)
        )
        self.head = nn.Sequential(unit(72, 48), unit(48, 32), nn.Conv2d(32, 5, 1))
        nn.init.constant_(self.head[-1].bias[0], -4.1)

    def forward(self, im):
        s = self.lowres(self.halfres(im))
        t = self.wide(s)
        return self.head(
            torch.cat([s, F.interpolate(t, size=s.shape[-2:], mode="nearest")], 1)
        )


def features(x):
    x = x.float()
    a = x[:, 0:1]
    b = x[:, 1:2]
    d = a - b
    above = F.relu(a - F.max_pool2d(b, 3, 1, 1))
    below = F.relu(-F.max_pool2d(-b, 3, 1, 1) - a)
    sm = F.avg_pool2d(a, 5, 1, 2, count_include_pad=False)
    return torch.cat(
        [
            (a - 122) / 74.0,
            (d / 37).clamp(-3, 3),
            (d.abs() / 38).clamp(0, 3),
            ((above + below) / 32).clamp(0, 3),
            ((a - sm) / 32).clamp(-3, 3),
        ],
        1,
    )


def decode(y, k=80):
    y = y.float()
    h, w = y.shape[-2:]
    prob = y[:, 0].sigmoid()
    keep = F.max_pool2d(prob, 3, 1, 1)
    score, ind = (prob * (prob == keep)).flatten(1).topk(min(k, h * w))
    raw = y[:, 1:].flatten(2).gather(2, ind.unsqueeze(1).expand(-1, 4, -1))
    x = 4 * (ind % w + 0.5 + raw[:, 0].clamp(-1, 1))
    v = 4 * (torch.div(ind, w, rounding_mode="floor") + 0.5 + raw[:, 1].clamp(-1, 1))
    bw = 12 * torch.exp(raw[:, 2].clamp(-1.6, 2.1))
    bh = 8 * torch.exp(raw[:, 3].clamp(-1.9, 2.1))
    return torch.stack([score, x, v, bw, bh], -1)


def middle(u, v, w):
    return cv2.max(cv2.min(u, v), cv2.min(w, cv2.max(u, v)))
