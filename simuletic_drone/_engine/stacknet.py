# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal multi-frame proposal network. Takes current, two previous frames and a historical reference."""

from collections import deque

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .temporalnet import MotionCNN, decode, middle, unit


class StackCNN(MotionCNN):
    def __init__(self):
        super().__init__()
        self.halfres[0] = unit(10, 16, s=2, k=5)


def features(x):
    x = x.float()
    a, u, v, b = x.split(1, 1)
    d = a - b
    high = F.relu(a - F.max_pool2d(b, 3, 1, 1))
    low = F.relu(-F.max_pool2d(-b, 3, 1, 1) - a)
    sm = F.avg_pool2d(a, 5, 1, 2, count_include_pad=False)
    signed = [d, u - b, v - b, a - u, u - v]
    stack = torch.cat([*signed, d.abs(), high + low, a - sm], 1)
    edge = F.max_pool2d(b, 3, 1, 1) + F.max_pool2d(-b, 3, 1, 1)
    return torch.cat(
        [
            (a - 122.0) / 74.0,
            ((edge - 15.0) / 41.0).clamp(-1, 3),
            (stack / 34.0).clamp(-3, 3),
        ],
        1,
    )


class StackMemory:
    def __init__(self, width=960):
        self.width = width
        self.images = deque(maxlen=13)

    def input(self, img):
        H, W = img.shape[:2]
        w = self.width
        h = max(16, int(round(H * w / W / 8)) * 8)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(
            gray, (w, h), interpolation=cv2.INTER_AREA if w <= W else cv2.INTER_LINEAR
        )
        p = self.images
        if p and (
            p[-1].shape != g.shape
            or cv2.absdiff(p[-1][::16, ::16], g[::16, ::16]).mean() > 28.0
        ):
            p.clear()
        if not p:
            self.images.append(g)
            return (np.stack([g, g, g, g]), None)
        ref = middle(p[-1], p[-min(4, len(p))], p[-min(9, len(p))])
        x = np.stack([g, p[-1], p[-min(2, len(p))], ref])
        p.append(g)
        return (x, (W / w, H / h))


def loadnet(path, device):
    from safetensors.torch import load_file

    net = StackCNN()
    net.load_state_dict(load_file(str(path)))
    return net.to(device=device, memory_format=torch.channels_last).eval()


@torch.inference_mode()
def infer(net, pack, device):
    x, meta = zip(*pack)
    v = torch.as_tensor(np.stack(x), device=device)
    x = features(v).contiguous(memory_format=torch.channels_last)
    out = decode(net(x)).cpu().numpy()
    y = []
    for rows, geo in zip(out, meta):
        if not geo:
            y.append([])
            continue
        p, q = geo
        y.append(
            [
                [
                    round(s, 6),
                    round(a * p, 4),
                    round(b * q, 4),
                    round(c * p, 4),
                    round(d * q, 4),
                ]
                for s, a, b, c, d in rows.tolist()
                if s >= 0.004 and a >= 0 and (b >= 0)
            ]
        )
    return y
