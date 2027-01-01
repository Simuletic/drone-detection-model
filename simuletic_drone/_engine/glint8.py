# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal native-resolution residual branch for faint, very small airborne objects."""

from collections import deque

import cv2
import numpy as np

from .native4 import middle, project_gray

bump = np.ones((7, 7), np.uint8)
tiny = np.ones((3, 3), np.uint8)
near = np.arange(-12, 12)


def frameslice(gray, xx, yy):
    return gray[
        np.clip(yy[:, None, None] + near[None, :, None], 0, gray.shape[0] - 1),
        np.clip(xx[:, None, None] + near[None, None, :], 0, gray.shape[1] - 1),
    ]


def find(a, b, step, limit=32):
    smooth = cv2.blur(a, (13, 13))
    shade = cv2.absdiff(a, smooth)
    far = cv2.blur(shade, (19, 19))
    if step:
        removed = cv2.max(
            cv2.subtract(cv2.erode(b, None), a), cv2.subtract(a, cv2.dilate(b, None))
        )
        peak = cv2.min(shade, removed)
    else:
        peak = shade
    energy = cv2.addWeighted(shade, 0.24, peak, 0.76, 0)
    pairs = cv2.blur(energy, (3, 3))
    rank = cv2.addWeighted(energy, 0.55, pairs, 0.95, 0)
    rank = cv2.subtract(rank, cv2.multiply(far, 3.8))
    thresh = cv2.bitwise_and(
        cv2.inRange(rank, 6, 255), cv2.compare(rank, cv2.dilate(rank, bump), cv2.CMP_EQ)
    )
    xx = cv2.findNonZero(thresh)
    if xx is None:
        return ([], [])
    x, y = xx.reshape(-1, 2).T
    pts = rank[y, x].astype("float32")
    low = far[y, x].astype("float32")
    rank = pts / (2.5 + low)
    ix = np.argsort(-rank, kind="stable")[: max(160, limit * 4)]
    p, q = (x[ix], y[ix])
    live = a[q, p].astype("float32")
    luma = smooth[q, p]
    sig = np.sign(luma - live)
    dark = sig > 0
    v = frameslice(a, p, q).astype("float32")
    n = v[:, 4:21, 4:21]
    around = np.concatenate(
        [
            n[:, 0:2].reshape(-1, 34),
            n[:, -2:].reshape(-1, 34),
            n[:, :, 0:2].reshape(-1, 34),
            n[:, :, -2:].reshape(-1, 34),
        ],
        1,
    )
    mean = around.mean(1)
    sd = around.std(1)
    span = np.maximum((mean - live) * sig, 0.0)
    opaque = span / (4.0 + sd)
    vis = (span >= 7) & (opaque >= 0.82) & (around.mean(1) > 25)
    if not vis.any():
        return ([], [])
    order = np.argsort(
        -np.minimum(14, opaque) * np.minimum(19, rank[ix]) ** 0.52, kind="stable"
    )
    used = set()
    keep = []
    for i in order:
        if not vis[i]:
            continue
        key = (p[i] // 5, q[i] // 5)
        if key in used:
            continue
        keep.append(int(i))
        used.add(key)
        if len(keep) >= limit:
            break
    return (p[keep], q[keep])


R, C = np.indices((24, 24))
R = R - 12
C = C - 12
DIST = np.maximum(np.abs(R), np.abs(C))
ring = DIST >= 8
band = (DIST >= 4) & (DIST <= 6)
inside = DIST <= 5
heart = DIST <= 1
outer = DIST >= 10


def refine(cur, prev, bg, x, y, sx, sy, steps):
    if not len(x):
        return (np.empty((0, 4)), np.empty((0, 3, 24, 24), "uint8"))
    v = np.stack([frameslice(a, x, y) for a in [cur, prev, bg]], 1)
    f = v[:, 0].astype("float32")
    med = f[:, ring].mean(1)
    sign = np.where(med >= f[:, 12, 12], 1.0, -1.0).astype("float32")
    raw = (med[:, None, None] - f) * sign[:, None, None]
    contrast = raw[:, 12, 12]
    mask = (raw > np.maximum(5.0, contrast * 0.31)[:, None, None]) & inside[None]
    weighted = np.maximum(0.0, raw) * mask / (1.0 + (0.05 * (R * R + C * C))[None])
    norm = weighted.sum((1, 2)).clip(0.001)
    dx = (weighted * C).sum((1, 2)) / norm
    dy = (weighted * R).sum((1, 2)) / norm
    width = (
        np.sqrt(np.maximum(0.0, (weighted * (C * C)).sum((1, 2)) / norm - dx * dx))
        * 3.58
        + 1.6
    )
    height = (
        np.sqrt(np.maximum(0.0, (weighted * (R * R)).sum((1, 2)) / norm - dy * dy))
        * 3.58
        + 1.6
    )
    z = np.column_stack(
        [(x + 0.5 + dx) * sx, (y + 0.5 + dy) * sy, width * sx, height * sy]
    )
    return (z, v)


class Scan:
    def __init__(self, width=2048, limit=24):
        self.width = width
        self.mem = deque(maxlen=8)
        self.limit = limit

    def observe(self, frame):
        a, sx, sy = project_gray(frame, self.width)
        h, w = a.shape
        p = self.mem
        if p and (
            a.shape != p[-1].shape
            or cv2.mean(cv2.absdiff(a[::14, ::14], p[-1][::14, ::14]))[0] > 28
        ):
            p.clear()
        last = p[-1] if p else a
        ref = (
            middle(last, p[-min(3, len(p))], p[-min(8, len(p))])
            if len(p) > 2
            else p[0]
            if p
            else a
        )
        n = len(p)
        x, y = find(a, ref, n, self.limit)
        p.append(a)
        return refine(a, last, ref, x, y, sx, sy, n)
