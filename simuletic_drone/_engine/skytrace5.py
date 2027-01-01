# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal scene and trajectory features. No labels, camera IDs, manual ROIs or future samples."""

import math
from collections import deque

import cv2
import numpy as np

from .fusion3 import similar
from .motionfusion import vehicle
from .recurring4 import Recurrence, sat


def aerial_grid(im):
    H, W = im.shape[:2]
    w = min(328, W)
    h = round(w * H / W)
    a = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
    b, g, r = cv2.split(a.astype("float32"))
    y = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    strip = np.where(np.mean(y, 1) > 22)[0]
    n = int(strip[0]) if len(strip) else 0
    z = cv2.GaussianBlur(y, (3, 3), 0.65)
    detail = cv2.subtract(cv2.dilate(z, None), cv2.erode(z, None)).astype("float32")
    rough = cv2.blur(detail, (7, 7))
    large = cv2.blur(detail, (19, 15))
    clear = (
        (rough < 12.5)
        & (large < 15.5)
        & (b + 29 > r)
        & (g + 26 > r)
        & (b + 24 > g)
        & (y > 72)
    )
    clear[:n] = False
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    smooth = cv2.morphologyEx(clear.astype("uint8"), cv2.MORPH_CLOSE, kernel)
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, np.ones((4, 4), "uint8"))
    count, ids, stats, _ = cv2.connectedComponentsWithStats(smooth)
    ok = np.zeros(count, "float32")
    for j in range(1, count):
        x, t, u, v, pix = stats[j]
        if u < 0.046 * w or v < 0.038 * h or pix < w * h * 0.004:
            continue
        top = sat(1.0 - (t - n - h * 0.055) / max(1, h * 0.14))
        span = sat(u / w * 4.8) * sat(pix / (w * h * 0.027))
        ok[j] = top * span
    mask = ok[ids]
    body = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    )
    air = cv2.GaussianBlur(body, (19, 19), 4.0)
    return (air, large, n)


def pixel_grid(a, first=None, prior=None):
    return (
        cv2.max(a, cv2.min(first, prior))
        if first is not None and prior is not None
        else a
    )


def join_sources(scores):
    allboxes = []
    for i, k in enumerate(["noAlign", "open", "sparse", "day"]):
        allboxes.extend(
            (
                (b[0] + (0.08 if i == 0 else 0.03 if i == 2 else 0.0), i, b)
                for b in scores[k]
                if b[0] >= 0.018
            )
        )
    slots = []
    for _, ix, b in sorted(allboxes, reverse=True):
        for best, a in slots:
            if similar(b, best):
                a[ix] = max(a[ix], b[0])
                break
        else:
            if len(slots) >= 36:
                continue
            a = [0.0] * 4
            a[ix] = b[0]
            slots.append((b, a))
    return slots


def patch(a, x, y, rx, ry):
    return a[max(0, y - ry) : y + ry + 1, max(0, x - rx) : x + rx + 1]


def inspect_box(mem, b):
    a = mem.a
    h, w = a.shape
    _, cx, cy, bw, bh = b
    x = int(cx / mem.sx)
    y = int(cy / mem.sy)
    rx = max(3, round(bw * 0.53 / mem.sx))
    ry = max(3, round(bh * 0.56 / mem.sy))
    x = max(0, min(w - 1, x))
    y = max(0, min(h - 1, y))
    add = max(6, min(32, round((rx + ry) * 0.59)))
    local = patch(a, x, y, rx + add, ry + add)
    mask = np.zeros_like(local)
    u = min(rx + add, x)
    v = min(ry + add, y)
    mask[max(0, v - ry) : v + ry + 1, max(0, u - rx) : u + rx + 1] = 1
    rim = 1 - mask
    mean, sd = cv2.meanStdDev(local, mask=rim)
    avg = mean.item()
    std = sd.item()
    detail = cv2.subtract(cv2.dilate(local, None), cv2.erode(local, None))
    gap = cv2.mean(detail, mask=rim)[0]
    touch = cv2.mean(detail, mask=cv2.dilate(mask, np.ones((7, 7), "uint8")) * rim)[0]
    core = patch(a, x, y, rx, ry)
    lo, hi, *_ = cv2.minMaxLoc(core)
    contrast = max(avg - lo, hi - avg)
    dark = avg - lo
    occupancy = (
        cv2.mean(
            cv2.inRange(cv2.absdiff(local, avg), max(11, contrast * 0.37), 255),
            mask=rim,
        )[0]
        / 255.0
    )
    facts = []
    if core.size >= 16:
        for lag, (pa, _) in mem.others:
            dx, dy, _ = mem.offsets.get(lag, (0, 0, False))
            ox = x + round(dx)
            oy = y + round(dy)
            if not (0 <= ox < w and 0 <= oy < h):
                continue
            alt = patch(pa, ox, oy, rx, ry)
            if alt.shape != core.shape:
                continue
            delta = cv2.absdiff(core, alt)
            span = cv2.minMaxLoc(alt)
            low = span[0]
            high = span[1]
            expand = max(low - lo, hi - high)
            change = cv2.mean(delta)[0]
            peak = cv2.minMaxLoc(delta)[1]
            large = cv2.mean(cv2.inRange(delta, 18, 255))[0] / 255.0
            power = sat((peak - 9) / 26.0) * sat(
                (change - 1.6) / 8.5 + 0.56 * sat((large - 0.015) / 0.1)
            )
            feature = max(
                sat((expand - 6) / 28),
                sat((high - low - 6) / 16) * sat((large - 0.07) / 0.32),
            )
            facts.append((lag, power, feature, peak))
    now = max((v[1] for v in facts if v[0] <= 4), default=0.0)
    past = max((v[1] for v in facts if v[0] >= 4), default=0.0)
    surprise = max((v[2] * v[1] for v in facts), default=0.0)
    far = max((v[2] * v[1] for v in facts if v[0] >= 9), default=0.0)
    return [avg, std, gap, touch, contrast, dark, occupancy, now, past, surprise, far]


def path_support(b, previous, w):
    _, x, y, bw, bh = b
    strength = stuck = glide = drift = 0.0
    limit = min(234.0, max(w * 0.051, (bw + bh) * 1.95))
    for lag in (1, 2, 4, 8):
        if len(previous) < lag:
            continue
        for s, u, v, tw, th in previous[-lag]:
            if max(tw, bw) > max(1, min(tw, bw)) * 2.65:
                continue
            d = math.hypot(u - x, v - y)
            if d > limit * lag:
                continue
            if lag >= 4:
                stuck = max(stuck, s * sat(2.0 - d / (1.9 + bw * 0.21)))
                continue
            if lag == 1:
                strength = max(strength, s * sat(1.45 - d / limit))
                drift = max(
                    drift,
                    s * sat((d - 1.1) / (bw * 0.31 + 1.4)) * sat(1.45 - d / limit),
                )
                if len(previous) >= 2:
                    for op, j, k, r, t in previous[-2]:
                        if max(tw, r) > max(1, min(tw, r)) * 2.65:
                            continue
                        err = math.hypot(j - (2 * u - x), k - (2 * v - y))
                        glide = max(
                            glide,
                            min(s, op)
                            * sat(1.46 - err / (4.0 + d * 0.36 + bw * 0.36))
                            * sat((d - 0.84) / (1.65 + 0.08 * bw)),
                        )
    return [strength, glide, drift, stuck]


class Observer:
    def __init__(self):
        self.memory = Recurrence()
        self.prev = deque(maxlen=8)
        self.grids = deque(maxlen=6)

    def observe(self, im, scores, objects, mem=None):
        if mem is None:
            mem = self.memory
            mem.update(im)
        if not mem.others:
            self.prev.clear()
            self.grids.clear()
        air, large, top = aerial_grid(im)
        if len(self.grids) >= 3:
            air = pixel_grid(air, self.grids[0], self.grids[-2])
        self.grids.append(air)
        h, w = air.shape
        H, W = im.shape[:2]
        slots = join_sources(scores)
        data = []
        for b, heads in slots:
            s, x, y, bw, bh = b
            hard, structure, repeat, attached, exact, avg = mem.cue(b)
            i = max(0, min(h - 1, int(y * h / H)))
            j = max(0, min(w - 1, int(x * w / W)))
            rx = max(4, round(0.74 * bw * w / W))
            ry = max(4, round(0.76 * bh * h / H))
            sky = float(air[i, j])
            broad = cv2.mean(patch(air, j, i, rx, ry))[0]
            rough = float(large[i, j])
            opt = inspect_box(mem, b)
            paths = path_support(b, self.prev, W)
            data.append(
                [
                    x,
                    y,
                    bw,
                    bh,
                    *heads,
                    hard,
                    structure,
                    repeat,
                    attached,
                    exact,
                    avg,
                    vehicle(b, objects),
                    x / W,
                    y / H,
                    bw * 1280 / W,
                    bh * 1280 / W,
                    sky,
                    broad,
                    rough,
                    len(self.prev),
                    *opt,
                    *paths,
                ]
            )
        self.prev.append([[max(a), *b[1:]] for b, a in slots if max(a) > 0.069])
        return np.asarray(data, "float64").reshape(-1, 38)
