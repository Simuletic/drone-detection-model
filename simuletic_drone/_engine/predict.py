# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
import math

import cv2
import numpy as np
import torch
from transformers import RfDetrForObjectDetection

from .base import read, sha


def to_tensor(ims, device):
    x = torch.from_numpy(np.stack(ims)).to(device).permute(0, 3, 1, 2).float() / 255
    return (
        x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]


def overlap(a, b):
    x, y, w, h = a[-4:]
    u, v, r, t = b[-4:]
    i = max(0, min(w, r, (w + r) * 0.5 - abs(u - x))) * max(
        0, min(h, t, (h + t) * 0.5 - abs(y - v))
    )
    return i / max(1e-05, w * h + r * t - i)


def dedup(a, top=30):
    result = []
    for b in sorted(a, key=lambda x: -x[0]):
        if all(
            (
                overlap(d, b) < 0.38
                and (
                    abs(d[1] - b[1]) > 0.35 * max(d[3], b[3])
                    or abs(d[2] - b[2]) > 0.35 * max(d[4], b[4])
                )
                for d in result
            )
        ):
            result.append(b)
        if len(result) == top:
            break
    return result


def windows(w, h, mode):
    if mode in ("full", "both"):
        yield (0, 0, w, h)
    if mode in ("tiles", "both"):
        side = min(min(w, h), int(max(w, h) * 0.61))

        def positions(stop):
            return np.rint(
                np.linspace(0, stop - side, 1 + math.ceil((stop - side) / (0.8 * side)))
            ).astype(int)

        for y in positions(h):
            for x in positions(w):
                yield (x, y, side, side)


def letter(im, size):
    h, w = im.shape[:2]
    ww = round(size * w / max(h, w))
    hh = round(size * h / max(h, w))
    i = (size - ww) // 2
    j = (size - hh) // 2
    a = cv2.resize(im, (ww, hh), interpolation=cv2.INTER_LINEAR)
    if ww != hh:
        a = cv2.copyMakeBorder(
            a,
            j,
            size - j - hh,
            i,
            size - i - ww,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
    return (a[:, :, ::-1], (i, j, ww, hh))


class Detect:
    def __init__(self, path, device):
        self.net = (
            RfDetrForObjectDetection.from_pretrained(
                path, local_files_only=True, use_safetensors=True
            )
            .to(device)
            .eval()
        )
        self.device = device

    @torch.inference_mode()
    def forward(self, ims):
        x = to_tensor(ims, self.device)
        o = self.net(pixel_values=x)
        scores = o.logits[:, :, 0].sigmoid()
        s, idx = scores.topk(32)
        b = torch.gather(o.pred_boxes, 1, idx[:, :, None].expand(-1, -1, 4))
        return torch.cat([s[:, :, None], b], -1).cpu().numpy()

    def run(self, ims, sz, mode, limit=8):
        pics = []
        info = []
        pred = [[] for _ in ims]
        for j, im in enumerate(ims):
            H, W = im.shape[:2]
            for x, y, w, h in windows(W, H, mode):
                a, dims = letter(im[y : y + h, x : x + w], sz)
                pics.append(a)
                info.append((j, x, y, w, h, *dims))
        out = np.concatenate(
            [self.forward(pics[i : i + limit]) for i in range(0, len(pics), limit)]
        )
        for row, (j, x, y, w, h, i0, j0, ww, hh) in zip(out, info):
            for sc, X, Y, U, V in row.tolist():
                u = (X * sz - i0) * w / ww
                v = (Y * sz - j0) * h / hh
                if 0 <= u < w and 0 <= v < h and (sc >= 0.0005):
                    pred[j].append([sc, u + x, v + y, U * sz * w / ww, V * sz * h / hh])
        return [np.round(dedup(a), 6).tolist() for a in pred]


__all__ = ["read", "sha", "torch"]
