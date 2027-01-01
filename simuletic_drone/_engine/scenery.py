# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Local contrast, appearance of surrounding sky and conservative causal motion evidence."""

import math

import cv2
import numpy as np

from .residual import History


def sat(x):
    return max(0.0, min(1.0, x))


class Nearby:
    def __init__(self):
        self.history = History()
        self.valid = False

    def start(self, a, video=True):
        H, W = a.shape[:2]
        self.scale = min(1.0, 1024.0 / max(H, W))
        a = (
            cv2.resize(
                a,
                (round(W * self.scale), round(H * self.scale)),
                interpolation=cv2.INTER_AREA,
            )
            if self.scale < 1
            else a
        )
        g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (3, 3), 0.65)
        self.a = a
        self.gray = g
        self.ref = self.history.update(g) if video else None
        self.valid = self.ref is not None
        if self.valid:
            mx = cv2.dilate(self.ref, None)
            mn = cv2.erode(self.ref, None)
            gap = cv2.max(cv2.subtract(g, mx), cv2.subtract(mn, g))
            delta = cv2.absdiff(g, self.ref)
            self.res = cv2.addWeighted(gap, 0.69, delta, 0.31, 0)
            self.noise = int(np.median(self.res[::15, ::15]))
        self.edge = cv2.subtract(cv2.dilate(g, None), cv2.erode(g, None))
        self.total = 0

    def inspect(self, b):
        x, y, w, h = [v * self.scale for v in b[-4:]]
        H, W = self.gray.shape
        if x < 0 or y < 0 or x >= W or (y >= H) or (min(w, h) < 0.5):
            return [0.0] * 6
        rw, rh = (max(5, w * 0.68), max(4, h * 0.71))
        l = max(0, int(x - rw))
        r = min(W, math.ceil(x + rw))
        t = max(0, int(y - rh))
        j = min(H, math.ceil(y + rh))
        s = (slice(t, j), slice(l, r))
        L = max(0, int(x - max(18, rw * 2.35)))
        R = min(W, math.ceil(x + max(18, rw * 2.35)))
        T = max(0, int(y - max(16, rh * 2.55)))
        B = min(H, math.ceil(y + max(16, rh * 2.55)))
        area = (j - t) * (r - l)
        ext = (B - T) * (R - L) - area
        if not area or ext < 12:
            return [0.0] * 6
        ring = (slice(T, B), slice(L, R))

        def extavg(z):
            return max(0.0, (cv2.sumElems(z[ring])[0] - cv2.sumElems(z[s])[0]) / ext)

        brightness = extavg(self.gray)
        rgb1 = cv2.sumElems(self.a[ring])
        rgb2 = cv2.sumElems(self.a[s])
        blue = (rgb1[0] - rgb2[0] - rgb1[2] + rgb2[2]) / ext
        texture = extavg(self.edge)
        smooth = sat((18 - texture) / 13.5)
        sky = (
            smooth
            * sat((brightness - 58) / 81.0 + 0.28 * sat((blue - 5) / 26))
            * sat((blue + 28) / 22)
        )
        if not self.valid:
            return [sky, smooth, 0.0, 0.0, 0.0, 0.0]
        z = self.res
        local = z[s]
        peak = float(cv2.minMaxLoc(local)[1])
        level = min(46, 8 + 2 * self.noise)
        _, warm = cv2.threshold(local, level, 1, cv2.THRESH_BINARY)
        strong = cv2.countNonZero(warm)
        density = strong / area
        nearby = extavg(z)
        mass = cv2.sumElems(local)[0] / area
        movement = sat((peak - level) / 30) * sat(
            strong / max(5.0, min(38.0, area * 0.042))
        )
        localized = sat((mass - 0.8 * nearby) / max(1.75, nearby * 0.48)) * sat(
            (15 - nearby) / 11
        )
        shape = sat((density - 0.006) / 0.046) * sat((0.82 - density) / 0.25)
        pattern = movement * max(0.24, localized) * max(0.3, shape)
        flat = sat((level + 4.0 - peak) / 8)
        return [sky, smooth, pattern, movement, flat, sat((nearby - 2) / 8)]
