# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Tiny target scorer. Scores are used for ranking and are not calibrated probabilities."""

import cv2
import numpy as np
import torch
from torch import nn

from .glint8 import band, heart, inside, outer, ring


def describe(a):
    if not len(a):
        return np.empty((0, 48), np.float32)
    y, n, o = a.astype("float32").transpose(1, 0, 2, 3)

    def tolerated(r):
        z = np.pad(r, ((0, 0), (1, 1), (0, 0)), mode="edge").reshape(-1, 24)
        mn = cv2.erode(z, None).reshape(-1, 26, 24)[:, 1:-1]
        mx = cv2.dilate(z, None).reshape(-1, 26, 24)[:, 1:-1]
        return np.maximum(0.0, np.maximum(mn - y, y - mx))

    d, e = (tolerated(o), tolerated(n))
    med = y[:, ring].copy().mean(1)
    sd = y[:, ring].copy().std(1)
    sign = np.sign(med - y[:, 12, 12])
    peak = np.abs(med - y[:, 12, 12])
    delta = (med[:, None, None] - y) * sign[:, None, None]
    g = np.abs(delta)
    anchor = delta[:, inside]
    edges = delta[:, ring]
    lim = np.maximum(5.0, peak * 0.32)
    occ = delta > lim[:, None, None]

    def frac(q, g):
        return q[:, g].copy().mean(1)

    def sigma(q, g):
        return q[:, g].copy().std(1)

    def high(q, g):
        return q[:, g].max(1)

    def stats(q):
        hi = high(q, heart)
        cx = frac(q, heart)
        ar = frac(q, inside)
        rim = frac(q, ring)
        return [
            hi,
            cx,
            ar,
            rim,
            hi / (peak + 4.0),
            cx / (rim + 1.0),
            ar / (rim + 0.5),
            (q[:, inside] > 7.0).mean(1),
            (q[:, ring] > 6.0).mean(1),
        ]

    out = [
        med,
        sd,
        sign,
        peak,
        peak / (sd + 4.0),
        peak / (frac(g, band) + 4.0),
        frac(delta, heart),
        sigma(y, heart),
        frac(delta, inside),
        sigma(y, inside),
        frac(g, band),
        sigma(y, band),
        high(g, ring),
        frac(g, ring),
        frac(occ, heart),
        frac(occ, inside),
        frac(occ, band),
        frac(occ, ring),
        sigma(n, heart),
        sigma(o, heart),
        sigma(o, inside),
        sigma(n, inside),
        sigma(o, ring),
        sigma(n, ring),
        high(g, band),
        frac(g, outer),
        np.abs(y[:, 12, 12] - n[:, 12, 12]),
        np.abs(y[:, 12, 12] - o[:, 12, 12]),
        frac(np.abs(n - o), inside),
        frac(np.abs(n - o), ring),
        *stats(d),
        *stats(e),
    ]
    return np.stack(out, 1).astype("float32")


def block(a, b, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


def dense(a, b):
    return nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Dropout(0.16))


class Tiny(nn.Module):
    def __init__(self, joint=True):
        super().__init__()
        self.joint = joint
        self.register_buffer("mean", torch.zeros(48))
        self.register_buffer("dev", torch.ones(48))
        self.stats = nn.Sequential(dense(48, 64), dense(64, 40))
        if joint:
            self.image = nn.Sequential(
                block(6, 16),
                block(16, 24, 2),
                block(24, 28),
                block(28, 36, 2),
                block(36, 40),
                block(40, 56, 2),
                nn.Flatten(),
            )
        self.mix = nn.Sequential(
            dense(40 + (56 * 9 if joint else 0), 48), nn.Linear(48, 1)
        )

    def forward(self, x, pixels=None):
        meta = self.stats(((x - self.mean) / self.dev).clamp(-5, 5))
        if self.joint:
            a, b, c = pixels.float().split(1, 1)
            base = a.mean((2, 3), keepdim=True)
            scale = (
                (a - base).square().mean((2, 3), keepdim=True).sqrt().clamp(7.0, 64.0)
            )
            y = torch.cat(
                [
                    (a - base) / scale,
                    (b - base) / scale,
                    (c - base) / scale,
                    (a - b) / 18.0,
                    (a - c) / 18.0,
                    (a - 144.0) / 55.0,
                ],
                1,
            )
            code = self.image(y.clamp(-6.0, 6.0))
            meta = torch.cat([meta, code], 1)
        return self.mix(meta).squeeze(1)


def model(path, joint, device):
    from safetensors.torch import load_file

    net = Tiny(joint)
    net.load_state_dict(load_file(str(path)))
    return net.to(device).eval()


@torch.inference_mode()
def predict(nets, pixels):
    if not len(pixels):
        return np.empty((0, len(nets)), "float32")
    ft = describe(pixels)
    device = nets[0].mean.device
    a = torch.from_numpy(ft).to(device)
    b = torch.from_numpy(pixels).to(device)
    return torch.stack([torch.sigmoid(n(a, b)) for n in nets], 1).cpu().numpy()
