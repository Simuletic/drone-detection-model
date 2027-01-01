# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Scene-relative recurrence. Camera displacement is estimated only from spatially dispersed landmarks."""

import math
from collections import deque

import cv2
import numpy as np

from .native4 import project_gray


def sat(x):
    return min(1.0, max(0.0, x))


def basis(a):
    h, w = a.shape
    k = min(1.0, 595.0 / max(h, w))
    return cv2.resize(a, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)


def motion(now, old, w, h):
    if now.shape != old.shape:
        return (0.0, 0.0, False)
    H, W = now.shape
    f = cv2.goodFeaturesToTrack(now, 124, 0.012, 13, blockSize=5)
    if f is None or len(f) < 11:
        return (0.0, 0.0, False)
    p, valid, err = cv2.calcOpticalFlowPyrLK(
        now, old, f, None, winSize=(23, 23), maxLevel=2
    )
    use = (valid.ravel() > 0) & (err.ravel() < 15.5)
    if use.sum() < 11:
        return (0.0, 0.0, False)
    u = f.reshape(-1, 2)[use]
    change = p.reshape(-1, 2)[use] - u
    m = np.median(change, 0)
    ok = np.linalg.norm(change - m, axis=1) < 1.23
    points = u[ok]
    if len(points) < max(10, 0.47 * len(u)):
        return (0.0, 0.0, False)
    if len(np.unique((points / [W, H] * 4).astype(int), axis=0)) < 4:
        return (0.0, 0.0, False)
    delta = np.median(change[ok], axis=0) * [w / W, h / H]
    if np.linalg.norm(delta) > 92:
        return (0.0, 0.0, False)
    return (float(delta[0]), float(delta[1]), True)


class Recurrence:
    def __init__(self):
        self.first = None
        self.past = deque(maxlen=17)

    def update(self, im):
        self.a, self.sx, self.sy = project_gray(im)
        self.now = basis(self.a)
        if self.past and (
            self.a.shape != self.past[-1][0].shape
            or cv2.mean(cv2.absdiff(self.now[::4, ::4], self.past[-1][1][::4, ::4]))[0]
            > 35
        ):
            self.past.clear()
            self.first = None
        self.cache = {}
        self.offsets = {}
        self.others = []
        for lag in (1, 4, 9, 17):
            if len(self.past) >= lag:
                self.others.append((lag, self.past[-lag]))
        if self.first is not None and (
            len(self.past) > 1 and self.first is not self.others[-1][1]
        ):
            self.others.append((40, self.first))
        self.past.append((self.a, self.now))
        if self.first is None:
            self.first = self.past[-1]

    def cue(self, b):
        k = tuple((round(float(x), 1) for x in b[1:]))
        if k not in self.cache:
            self.cache[k] = self.detail(b)
        return self.cache[k]

    def detail(self, b):
        if not self.others:
            return [0.0] * 6
        _, x, y, bw, bh = b
        a = self.a
        h, w = a.shape
        u = round(x / self.sx)
        v = round(y / self.sy)
        rx = min(142, max(5, round(0.58 * bw / self.sx)))
        ry = min(92, max(4, round(0.61 * bh / self.sy)))
        l = max(0, u - rx)
        t = max(0, v - ry)
        r = min(w, u + rx + 1)
        d = min(h, v + ry + 1)
        if r - l < 6 or d - t < 6:
            return [0.0] * 6
        target = a[t:d, l:r]
        sd = cv2.meanStdDev(target)[1].item()
        if sd < 4:
            return [0.0] * 6
        pad = min(18, max(6, round((rx + ry) * 0.38)))
        L = max(0, l - pad)
        T = max(0, t - pad)
        R = min(w, r + pad)
        D = min(h, d + pad)
        ring = a[T:D, L:R]
        rim = np.ones_like(ring)
        rim[t - T : d - T, l - L : r - L] = 0
        texture = cv2.subtract(cv2.dilate(ring, None), cv2.erode(ring, None))
        edge = cv2.mean(texture, mask=rim)[0]
        light, spread = cv2.meanStdDev(ring, mask=rim)
        contact = rim * cv2.dilate(1 - rim, np.ones((9, 9), "uint8"))
        connected = cv2.mean(texture, mask=contact)[0]
        structure = max(
            sat((edge - 4.1) / 10),
            sat((connected - 5.0) / 12.0),
            sat((spread.item() - 9.0) / 24.0),
        )
        pale = sat((light.item() - 80.0) / 86) * sat((16.0 - spread.item()) / 12.0)
        lo, hi, *_ = cv2.minMaxLoc(target)
        dark = sat((light.item() - lo - 8) / 28.0)
        white = sat((hi - light.item() - 14) / 38.0)
        values = []
        for lag, (prev, small) in self.others:
            if lag not in self.offsets:
                self.offsets[lag] = motion(self.now, small, w, h)
            dx, dy, known = self.offsets[lag]
            xl = max(0, l + round(dx) - 4)
            yt = max(0, t + round(dy) - 4)
            area = prev[yt : min(h, d + round(dy) + 4), xl : min(w, r + round(dx) + 4)]
            if area.shape[0] < d - t or area.shape[1] < r - l:
                continue
            _, coef, _, (i, j) = cv2.minMaxLoc(
                cv2.matchTemplate(area, target, cv2.TM_CCOEFF_NORMED)
            )
            diff = cv2.absdiff(target, area[j : j + d - t, i : i + r - l])
            displacement = math.hypot(xl + i - l - dx, yt + j - t - dy)
            rigid = sat((3.15 - displacement) / 2.13)
            mean = cv2.mean(diff)[0]
            amount = cv2.norm(diff, cv2.NORM_L2) / math.sqrt(target.size)
            peak = cv2.minMaxLoc(diff)[1]
            similar = (
                sat((coef - 0.72) / 0.203)
                * sat((1.0 - amount / max(sd, 12.0)) / 0.53)
                * sat((22.0 - mean) / 15.0)
            )
            exact = (
                sat((coef - 0.95) / 0.043)
                * sat((23.0 - peak) / 18.0)
                * sat((3.9 - mean) / 3.0)
            )
            values.append(
                (
                    lag,
                    similar * rigid,
                    exact * rigid,
                    known,
                    sat((math.hypot(dx, dy) - 1.5) / 3.4),
                )
            )
        if not values:
            return [0.0] * 6
        sim = sum((v[1] for v in values))
        avg = sim / len(values)
        earliest = max((v[1] for v in values if v[0] >= 4), default=0.0)
        anchor = max((v[1] for v in values if v[0] >= 9), default=0.0)
        exact = max((v[2] for v in values if v[0] >= 4), default=0.0)
        attached = max((v[1] * v[4] * int(v[3]) for v in values), default=0.0)
        repeat = max(
            sat((sim - 1.11) / 1.8) * sat(avg * 1.65),
            sat((anchor - 0.6) / 0.4) * sat((sim - 0.78) / 0.9),
        )
        context = max(structure, 0.93 * white * (1.0 - dark), 0.32 * (1.0 - pale))
        grounded = max(
            repeat * context,
            earliest * exact * structure,
            attached * sat((sim - 0.65) / 0.85) * sat(0.68 + 1.15 * context),
        )
        return [grounded, structure, repeat, attached, exact, avg]

    def filter(self, boxes, factor):
        if not factor:
            return boxes
        result = []
        for b in boxes:
            p = b[0]
            if p >= 0.15:
                hard, structure, repeat, attached, exact, avg = self.cue(b)
                score = sat((p - 0.64) / 0.3)
                p *= 1.0 - sat(factor * hard * (1.0 - score * 0.39))
            result.append([round(float(p), 6), *b[1:]])
        return sorted(result, reverse=True)
