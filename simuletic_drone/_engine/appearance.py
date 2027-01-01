# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Independent native-pixel checks for diffuse sky shapes and fixed scene details."""

import math
from collections import deque

import cv2
import numpy as np


def bounds(a, x, y):
    return max(x, min(y, a))


def clip(a):
    return bounds(a, 0.0, 1.0)


class Local:
    def __init__(self):
        self.history = deque(maxlen=10)

    def update(self, im, still=False):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if still or (
            self.history
            and (
                g.shape != self.history[-1].shape
                or cv2.absdiff(g[::18, ::18], self.history[-1][::18, ::18]).mean() > 34
            )
        ):
            self.history.clear()
        self.history.append(g)
        self.im = im

    def measure(self, b):
        g = self.history[-1]
        H, W = g.shape
        x, y, w, h = b[-4:]
        cx = int(round(x))
        cy = int(round(y))
        rx = max(3, round(0.58 * w))
        ry = max(3, round(0.6 * h))
        ax = max(13, round(rx * 2.35))
        ay = max(13, round(ry * 2.46))
        l = max(0, cx - ax)
        r = min(W, cx + ax + 1)
        t = max(0, cy - ay)
        d = min(H, cy + ay + 1)
        if r - l < 10 or d - t < 10:
            return [0.0] * 14
        gray = g[t:d, l:r]
        x1 = max(0, cx - rx - l)
        x2 = min(r - l, cx + rx - l + 1)
        y1 = max(0, cy - ry - t)
        y2 = min(d - t, cy + ry - t + 1)
        s = np.s_[y1:y2, x1:x2]
        center = gray[s]
        if min(center.shape) < 2:
            return [0.0] * 14
        ring = np.ones_like(gray)
        ring[s] = 0
        bgr = cv2.mean(self.im[t:d, l:r], mask=ring)
        mean = cv2.mean(gray, mask=ring)[0]
        edge = cv2.subtract(cv2.dilate(gray, None), cv2.erode(gray, None))
        texture = cv2.mean(edge, mask=ring)[0]
        sky = (
            clip((19.0 - texture) / 13)
            * clip((mean - 60) / 65)
            * clip((bgr[0] - bgr[2] + 26) / 20)
        )
        blur = cv2.GaussianBlur(gray, (3, 3), 0.65)
        lo, hi, *_ = cv2.minMaxLoc(blur[s])
        bright = hi - mean
        dark = mean - lo
        strongest = cv2.minMaxLoc(edge[s])[1]
        sigmas = [1.15, 2.4]
        slow = cv2.GaussianBlur(gray, (11, 11), sigmas[1])
        fast = cv2.GaussianBlur(gray, (7, 7), sigmas[0])
        r1 = cv2.minMaxLoc(cv2.absdiff(gray, fast)[s])[1]
        r2 = cv2.minMaxLoc(cv2.absdiff(blur, slow)[s])[1]
        stability = 0.0
        move = 0.0
        valid = 0.0
        avg = 0.0
        low = 0.0
        ix = max(0, cx - rx - 3)
        iy = max(0, cy - ry - 3)
        jx = min(W, cx + rx + 4)
        jy = min(H, cy + ry + 4)
        small = g[iy:jy, ix:jx]
        if min(small.shape) > 5 and max(w, h) < 0.48 * W:
            local_center = cv2.GaussianBlur(small, (3, 3), 0.68)
            margin = min(5, max(2, round(W / 720)))
            h, w0 = small.shape
            for lag in [1, 3, 7]:
                if len(self.history) <= lag:
                    continue
                then = self.history[-1 - lag]
                xa = max(0, ix - margin)
                ya = max(0, iy - margin)
                context = then[ya : min(H, jy + margin), xa : min(W, jx + margin)]
                v, _, (x0, y0), _ = cv2.minMaxLoc(
                    cv2.matchTemplate(context, small, cv2.TM_SQDIFF)
                )
                other = cv2.GaussianBlur(
                    context[y0 : y0 + h, x0 : x0 + w0], (3, 3), 0.68
                )
                diff = cv2.absdiff(local_center, other)[2:-2, 2:-2]
                shift = math.hypot(x0 + xa - ix, y0 + ya - iy)
                level = float(cv2.minMaxLoc(diff)[1])
                avg += cv2.mean(diff)[0]
                stable = clip((18 - level) / 11) * clip((3.3 - cv2.mean(diff)[0]) / 2.3)
                stability += stable * clip((4.8 - shift) / 3.0)
                low += int(level < 14)
                move = max(move, level)
                valid += 1.0
        return [
            sky,
            mean,
            texture,
            dark,
            bright,
            strongest,
            r1,
            r2,
            stability / max(1.0, valid),
            move,
            valid,
            avg / max(1.0, valid),
            low,
            w * 640.0 / W,
        ]
