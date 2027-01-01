# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal reappearance check. Detect fixed texture that is briefly revealed behind a vehicle or person."""

import math
from collections import deque

import cv2
import numpy as np

from .appearance import clip


class Fixed:
    def __init__(self, width=1152):
        self.width = width
        self.history = deque(maxlen=32)

    def update(self, im):
        H, W = im.shape[:2]
        w = min(W, self.width)
        h = round(H * w / W)
        a = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if W != w:
            a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
        a = cv2.GaussianBlur(a, (3, 3), 0.65)
        if self.history and (
            self.history[-1].shape != a.shape
            or cv2.absdiff(a[::14, ::14], self.history[-1][::14, ::14]).mean() > 30
        ):
            self.history.clear()
        self.fx = w / W
        self.fy = h / H
        self.history.append(a)

    def detail(self, box):
        q, x, y, w, h = box
        now = self.history[-1]
        H, W = now.shape
        u = round(x * self.fx)
        v = round(y * self.fy)
        a = max(5, round(0.57 * w * self.fx))
        b = max(5, round(0.56 * h * self.fy))
        l = max(0, u - a)
        r = min(W, u + a + 1)
        t = max(0, v - b)
        d = min(H, v + b + 1)
        if r - l < 6 or d - t < 6:
            return [0.0] * 5
        tile = now[t:d, l:r]
        std = float(cv2.meanStdDev(tile)[1].item())
        ht = max(0, v - 2 * b)
        hl = max(0, u - 2 * a)
        scene = now[ht : min(H, v + 2 * b + 1), hl : min(W, u + 2 * a + 1)]
        edge = cv2.subtract(cv2.dilate(scene, None), cv2.erode(scene, None))
        mask = np.ones_like(scene)
        mask[t - ht : d - ht, l - hl : r - hl] = 0
        surrounding = cv2.mean(edge, mask=mask)[0]
        boundary = cv2.dilate(cv2.subtract(1, mask), np.ones((7, 7), "uint8")) * mask
        contact = cv2.mean(edge, mask=boundary)[0]
        affinity = max(clip((surrounding - 4.5) / 7), clip((contact - 5.0) / 9))
        if affinity < 0.05:
            return [0.0, 0.0, 0.0, 0.0, std]
        match = []
        early = []
        oldest = []
        hard = []
        for lag in (1, 3, 6, 9, 15, 23, 31):
            if lag >= len(self.history):
                continue
            then = self.history[-lag - 1]
            lt = max(0, l - 7)
            tt = max(0, t - 7)
            prev = then[tt : min(H, d + 7), lt : min(W, r + 7)]
            z = cv2.matchTemplate(prev, tile, cv2.TM_CCOEFF_NORMED)
            _, value, _, (i, j) = cv2.minMaxLoc(z)
            comp = prev[j : j + d - t, i : i + r - l]
            residual = cv2.absdiff(tile, comp)
            peak = cv2.minMaxLoc(residual)[1]
            avg = cv2.mean(residual)[0]
            displacement = math.hypot(i + lt - l, j + tt - t)
            best = (
                clip((19.0 - peak) / 10.0)
                * clip((4.0 - avg) / 2.0)
                * clip((3.0 - displacement) / 2.0)
            )
            match.append(best)
            if lag <= 3:
                early.append(best)
            if lag >= 6:
                oldest.append(best)
            if std > 6:
                coef = value
                hard.append(
                    clip((float(coef) - 0.92) / 0.065)
                    * clip((60.0 - peak) / 31.0)
                    * clip((8.0 - displacement) / 3.0)
                )
        return [
            sum(match) * affinity,
            sum(early) * affinity,
            sum(oldest) * affinity,
            sum(hard) * affinity,
            std,
        ]

    def apply(self, boxes, factor):
        out = []
        for box in boxes:
            s, x, y, w, h = box
            if s >= 0.24 and factor and (len(self.history) > 1):
                v, e, o, hard, std = self.detail(box)
                older = max(clip((o - 0.72) / 0.8), clip((hard - 1.2) / 1.2))
                short = clip((e - 0.86) / 1.0) * clip((std - 10) / 11.0)
                static = max(older, short * 0.83) * clip((0.94 - s) / 0.29)
                s *= 1.0 - factor * static
            out.append([round(s, 7), x, y, w, h])
        return sorted(out, reverse=True)
