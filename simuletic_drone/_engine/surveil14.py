# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal second look at the same potential aircraft. No camera-specific features or future samples."""

from collections import deque

import cv2
import numpy as np

from .fixture14 import patches
from .fusion3 import merge, similar


def assemble(outdoor, day, multiscale):
    heads = [
        [list(map(float, b)) for b in a if b[0] >= 0.5]
        for a in (outdoor, day, multiscale)
    ]
    pairs = {}
    for j, boxes in enumerate(heads):
        for b in boxes:
            key = tuple(b[1:])
            if key not in pairs:
                pairs[key] = np.zeros(3)
            pairs[key][j] = max(b[0], pairs[key][j])
    out = []
    for key, y in pairs.items():
        values = [
            max((z[0] for z in boxes if similar([0, *key], z)), default=0.0)
            for boxes in heads
        ]
        out.append([*key, *y, *values])
    return np.asarray(out, float).reshape(-1, 10)


def sat(x):
    return np.clip(x, 0.0, 1.0)


def ridge(x):
    z = x.astype("float32")
    n = len(z)
    if not n:
        return np.empty((0, 5))
    y = np.arange(24, 56)
    offsets = np.arange(17, 48)
    a = offsets[:, None, None] + np.rint(
        np.arange(-2, 3)[None, :, None] * 0.061 * (y - 24)
    ).astype("int32")
    a = a.reshape(-1, len(y))
    center = z[:, y[None], a]
    s = np.maximum(3.0, np.std(z[:, 12:27, 19:45], axis=(1, 2)))
    side = np.std(z[:, 8:34, np.r_[1:17, 47:64]], axis=(1, 2))
    best = np.zeros((len(z), 4))
    threshold = np.maximum(4.0, np.minimum(14.0, s * 0.29))[:, None, None]
    for r in [3, 6]:
        le = center - z[:, y[None], a - r]
        ri = center - z[:, y[None], a + r]
        dark = np.minimum(-le, -ri)
        bright = np.minimum(le, ri)
        block = np.maximum(
            sat(dark / threshold).mean(-1), sat(bright / threshold).mean(-1)
        )
        run = np.maximum(sat(dark / threshold), sat(bright / threshold))
        parts = run.reshape(n, -1, 4, 8).mean(3)
        sym = np.minimum(block, parts.min(2))
        u = np.abs(a[:, 0] - 31.5)
        vote = (block * 0.78 + sym * 0.22) * np.clip(1.34 - u * 0.045, 0.45, 1.0)
        thick = np.maximum(np.maximum(le, ri).mean(-1), np.maximum(-le, -ri).mean(-1))
        score = np.stack([vote.max(1), sym.max(1), block.max(1), thick.max(1)], axis=1)
        best = np.maximum(best, score)
    return np.column_stack([best, side])


def compare(gray, previous, row):
    if previous is None:
        return (0.0, 0.0, 0.0, 0.0)
    x, y, w, h = row[:4]
    sw = max(9, min(125, int(round(w * 1.14))))
    sh = max(9, min(125, int(round(h * 1.18))))
    x = max(0.0, min(float(x), gray.shape[1] - 1.0))
    y = max(0.0, min(float(y), gray.shape[0] - 1.0))
    body = cv2.getRectSubPix(gray, (sw, sh), (x, y))
    z = cv2.getRectSubPix(previous, (sw + 4, sh + 4), (x, y))
    u = body.astype(np.float32)
    power = float(np.std(u))
    if power < 1.0:
        return (0.0, 0.0, 0.0, 0.0)
    result = cv2.matchTemplate(z, body, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x1, y1) = cv2.minMaxLoc(result)
    rel = float(result[2, 2])
    frag = z[y1 : y1 + sh, x1 : x1 + sw].astype(np.float32)
    delta = u - frag
    delta -= delta.mean()
    rmse = float(np.sqrt(np.mean(delta**2)))
    norm = np.clip(1.0 - rmse / (power + 3.0), 0.0, 1.0)
    return (peak, rel, norm, float(np.hypot(x1 - 2, y1 - 2)))


M = 36


class Observe:
    def __init__(self):
        self.first = None
        self.buf = deque(maxlen=6)
        self.sites = deque(maxlen=28)
        self.n = 0

    def feed(self, im, p):
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        chips = patches(gray, p)
        if len(p):
            last = self.buf[-1] if self.buf else None
            recent = self.buf[0] if len(self.buf) > 1 else None
            prev = np.array(
                [
                    [*compare(gray, ref, q)]
                    for q in p
                    for ref in (self.first, last, recent)
                ],
                float,
            ).reshape(-1, 12)
            old = np.concatenate(self.sites) if self.sites else np.empty((0, 4))
            if len(old):
                change = p[:, None, :2] - old[None, :, :2]
                scale = np.maximum(7.0, p[:, 2:4])[:, None, :]
                consistent = (
                    np.abs(
                        np.log(
                            np.maximum(2.0, old[None, :, 2:4])
                            / np.maximum(2.0, p[:, None, 2:4])
                        )
                    )
                    < 0.43
                ).all(-1)
                d = np.linalg.norm(change / scale, axis=2)
                tight = np.linalg.norm(change, axis=2) < 1.1 + 0.043 * scale[:, :, 0]
                count = np.stack(
                    [((d < 0.35) & consistent).sum(1), (tight & consistent).sum(1)], 1
                )
            else:
                count = np.zeros((len(p), 2))
            z = chips.astype("float32")
            v = z[:, 12:28, 21:43]
            intensity = v.std((1, 2))
            med = z[:, 9:35, np.r_[1:17, 47:64]].mean((1, 2))
            dark = med - v.min((1, 2))
            white = v.max((1, 2)) - med
            cv = np.column_stack(
                [
                    p,
                    prev,
                    ridge(chips),
                    count,
                    np.full(len(p), self.n),
                    intensity,
                    dark,
                    white,
                    med,
                ]
            )
            assert cv.shape == (len(p), M - 2)
        else:
            cv = np.empty((0, M - 2))
        self.sites.append(p[:, :4].copy())
        self.buf.append(gray)
        if self.first is None:
            self.first = gray
        self.n += 1
        return (cv, chips)


def select(z, s):
    return merge(
        [
            [float(v), *map(float, a[:4])]
            for a, v in zip(z, s, strict=True)
            if v >= 0.001
        ],
        [],
    )
