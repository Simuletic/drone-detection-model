# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Independent spot, attachment and change checks for the native camera plane."""

from collections import deque

import cv2
import numpy as np


def bound(x):
    return min(1.0, max(0.0, x))


def line_features(a, u, v, w, h):
    l, t, r, d = (
        max(0, u - w),
        max(0, v - h),
        min(a.shape[1], u + w + 1),
        min(a.shape[0], v + h + 1),
    )
    ext = max(12, round(1.7 * max(w, h)))
    L, T, R, B = (
        max(0, l - ext),
        max(0, t - ext),
        min(a.shape[1], r + ext),
        min(a.shape[0], d + ext),
    )
    if r <= l or d <= t:
        return [0.0] * 7
    area = a[T:B, L:R]
    if area.size > 18000:
        k = 110.0 / max(area.shape)
        area = cv2.resize(
            area,
            (round(area.shape[1] * k), round(area.shape[0] * k)),
            interpolation=cv2.INTER_AREA,
        )
    else:
        k = 1.0
    yy, xx = np.ogrid[: area.shape[0], : area.shape[1]]
    cx = (u - L + 0.5) * k - 0.5
    cy = (v - T + 0.5) * k - 0.5
    i = np.abs(xx - cx)
    j = np.abs(yy - cy)
    center = (i <= max(1.1, k * w)) & (j <= max(1.1, k * h))
    m = center.astype("uint8")
    rim = cv2.dilate(m, np.ones((7, 7), "uint8")) - m
    if not np.any(rim):
        return [0.0] * 7
    level, sd = cv2.meanStdDev(area, mask=rim)
    level = level.item()
    sd = sd.item()
    minimum, maximum, *_ = cv2.minMaxLoc(area, mask=m)
    span = max(level - minimum, maximum - level)
    bright = level - minimum < maximum - level
    if span < 6.0:
        return [0.0, 0.0, 0.0, float(bright), 0.0, level, sd]
    c = max(8.0, span * 0.31)
    mask = (
        cv2.inRange(area, level + c, 255.0)
        if bright
        else cv2.inRange(area, 0.0, level - c)
    )
    mask[mask > 0] = 1
    n, z, stats, pts = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        return [0.0, 0.0, 0.0, float(bright), 0.0, level, sd]
    central = z[center]
    cnt = np.bincount(central, minlength=n)[1:]
    num = int(cnt.sum())
    if not num:
        return [0.0, 0.0, 0.0, float(bright), 0.0, level, sd]
    x, y, bw, bh, ar = stats[1:].T
    rx = np.maximum(cx - x, x + bw - cx)
    ry = np.maximum(cy - y, y + bh - cy)
    outside = np.maximum(rx - w * k, ry - h * k)
    length = np.clip((outside - 1) / max(3.0, ext * k * 0.46), 0.0, 1.0)
    flag = length * cnt / num
    attached = flag.sum()
    detached = (length < 0.2) * cnt
    coverage = (cnt * length / np.maximum(ar, 1)).max()
    fill = float(num / len(central))
    return [
        float(attached),
        float(flag.max()),
        float(detached.sum() / num),
        float(bright),
        fill,
        level,
        sd,
    ]


class Context:
    def __init__(self):
        self.memory = deque(maxlen=13)
        self.first = None

    def advance(self, gray, H, W, b):
        if self.first is None or self.first.shape != gray.shape:
            self.first = gray
            self.memory.clear()
        out = []
        sx, sy = (gray.shape[1] / W, gray.shape[0] / H)
        m = self.memory
        for x, y, w, h in b[:, :4]:
            u = max(0, min(gray.shape[1] - 1, round(x * sx - 0.5)))
            v = max(0, min(gray.shape[0] - 1, round(y * sy - 0.5)))
            rx = max(2, min(110, round(w * sx * 0.52)))
            ry = max(2, min(84, round(h * sy * 0.52)))
            z = line_features(gray, u, v, rx, ry)
            l, t, r, d = (
                max(0, u - rx),
                max(0, v - ry),
                min(gray.shape[1], u + rx + 1),
                min(gray.shape[0], v + ry + 1),
            )
            roi = np.s_[t:d, l:r]
            now = gray[roi]
            a, b0, *_ = cv2.minMaxLoc(now)
            span = max(12.0, b0 - a)
            if not m:
                out.append(z + [0.0] * 6)
                continue

            def amount(prev):
                before = prev[roi]
                raw = cv2.absdiff(now, before)
                shift = cv2.max(
                    cv2.subtract(cv2.erode(before, None), now),
                    cv2.subtract(now, cv2.dilate(before, None)),
                )
                delta = cv2.mean(shift)[0]
                peak = cv2.minMaxLoc(shift)[1]
                amp = cv2.mean(raw)[0]
                return [
                    bound((peak - 4) / max(13, span * 0.7))
                    * bound((delta + 0.25 * amp) / max(1.9, 0.05 * span)),
                    bound((amp - 0.6) / max(3, span * 0.14)),
                ]

            first = amount(self.first)
            last = amount(m[-1])
            older = amount(m[-min(len(m), 8)]) if len(m) >= 3 else first
            out.append(z + first + last + older)
        m.append(gray)
        return np.array(out, "float32").reshape(-1, 13)
