# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal camera memory for static structure filtering and a separate high-recall sky path.
No annotations, recording identifiers, camera-specific calibration, or future frames.
The first image is never assumed to be empty.
"""

from collections import deque

import cv2
import numpy as np

G = np.linspace(-1.35, 1.35, 35, dtype=np.float32)
R = np.maximum(np.abs(G[:, None]), np.abs(G[None, :]))
CENTER = R <= 0.49
SMALL = R <= 0.35
RIM = (R >= 0.73) & (R <= 0.93)
FAR = R >= 0.94
DIL = np.ones((3, 3), np.uint8)
SIZE = 36


def candidates(left, right):
    rows = {}
    keep = []
    for key, source in enumerate((left, right)):
        for score, x, y, w, h in source:
            if score < 0.032:
                continue
            coords = (float(x), float(y), float(w), float(h))
            if coords not in rows:
                keep.append(coords)
                rows[coords] = [0.0, 0.0]
            rows[coords][key] = max(float(score), rows[coords][key])
    return np.asarray([[*z, *rows[z]] for z in keep], np.float64).reshape(-1, 6)


def stamps(src, xx, yy):
    return (
        cv2.remap(src, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        .reshape((-1, len(G), len(G)))
        .astype(np.float32)
    )


def pack(points, field, im, first, last, other, age):
    n = len(points)
    if not n:
        return np.empty((0, SIZE), np.float64)
    H, W = im.shape[:2]
    x, y, u, v, s, t = points.T
    xyz = np.column_stack(
        [points[:, :4], np.zeros((n, 11)), x / W, y / H, u * 1280 / W]
    )
    zone = field.query(xyz)
    w = np.maximum(u, 6).astype("float32")
    h = np.maximum(v, 6).astype("float32")
    xx = (
        np.tile((x[:, None] + w[:, None] * G[None, :])[:, None, :], (1, len(G), 1))
        .astype("float32")
        .reshape(-1, len(G))
    )
    yy = (
        np.tile((y[:, None] + h[:, None] * G[None, :])[:, :, None], (1, 1, len(G)))
        .astype("float32")
        .reshape(-1, len(G))
    )
    a = stamps(im, xx, yy)
    far = a[:, FAR]
    side = a[:, RIM]
    obj = a[:, CENTER]
    mid = a[:, SMALL]
    level = np.median(far, axis=1)
    spread = far.std(1)
    sd = side.std(1)
    dark = np.maximum(level - np.sort(mid, axis=1)[:, 3], 0.0)
    light = np.maximum(np.sort(mid, axis=1)[:, -4] - level, 0.0)
    direction = np.where(dark > light, 1.0, -1.0).astype("float32")
    contrast = np.maximum(4.0, np.maximum(dark, light))
    signed = (level[:, None] - obj) * direction[:, None]
    threshold = np.maximum(8.0, 0.44 * contrast)[:, None]
    core = signed > threshold
    area = core.mean(1)
    border = ((level[:, None] - side) * direction[:, None] > threshold).mean(1)
    remote = ((level[:, None] - far) * direction[:, None] > threshold).mean(1)
    power = np.maximum(0.05, np.sqrt(np.mean((obj - level[:, None]) ** 2, axis=1)))
    focus = np.maximum(1.0, np.abs(obj - level[:, None])) * core.astype("float32")
    mass = np.maximum(1.0, focus.sum(1))

    def evaluate(ref):
        if ref is None:
            return np.zeros((n, 3))
        z = stamps(ref, xx, yy)
        y = z[:, CENTER]
        c = np.median(z[:, FAR], axis=1)
        g = (level - c).clip(-35, 35)
        diff = (y - obj + g[:, None]) * direction[:, None]
        raw = (diff.clip(min=0) * focus).sum(1) / mass / contrast
        offset = np.abs(obj - y - g[:, None])
        relative = np.sqrt(np.mean(offset**2, 1)) / power
        low = (
            cv2.erode(z.reshape(-1, len(G)), DIL).reshape(z.shape)[:, CENTER]
            + g[:, None]
        )
        high = (
            cv2.dilate(z.reshape(-1, len(G)), DIL).reshape(z.shape)[:, CENTER]
            + g[:, None]
        )
        evidence = np.maximum(np.maximum(0.0, low - obj), obj - high)
        clean = np.sum(focus * evidence, axis=1) / mass / contrast
        return np.stack([raw, relative, clean], 1)

    base = evaluate(first)
    prev = evaluate(last) if age > 1 else base
    ref = evaluate(other) if age > 3 else base
    a = np.column_stack(
        [
            points,
            zone,
            np.full(n, age),
            level,
            spread,
            sd,
            dark,
            light,
            area,
            border,
            remote,
            power,
            base,
            prev,
            ref,
        ]
    )
    assert a.shape[1] == SIZE
    return a


class Memory:
    def __init__(self):
        self.age = 0
        self.first = None
        self.last = None
        self.refs = deque(maxlen=3)

    def feed(self, im, grid, raw):
        pix = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if self.first is not None and pix.shape != self.first.shape:
            raise ValueError("Camera resolution changed. Call reset() after a cut.")
        p = candidates(raw["multiscale"], raw["detail"])
        out = pack(
            p,
            grid,
            pix,
            self.first,
            self.last,
            self.refs[0] if self.refs else None,
            self.age,
        )
        if self.age % 4 == 0:
            self.refs.append(pix)
        if not self.age:
            self.first = pix
        self.age += 1
        self.last = pix
        return out
