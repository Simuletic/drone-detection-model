# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Detect recurring background at a fixed camera without requiring drones to keep moving."""

import math
from collections import deque

import cv2
import numpy as np

from .motionfusion import support, vehicle
from .native4 import project_gray
from .union import agrees


def unit(x):
    return min(1.0, max(0.0, x))


def proximity(b, candidates):
    return max([p[0] for p in candidates if agrees(b, p)] + [0.0])


def illumination(img, reg):
    return cv2.mean(img, mask=reg)[0]


def extract(a, b, clips, sx, sy):
    _, x, y, w, h = b
    H, W = a.shape
    cx = round(x / sx)
    cy = round(y / sy)
    rx = max(3, round(w * 0.56 / sx))
    ry = max(3, round(h * 0.59 / sy))
    l = max(0, cx - rx)
    r = min(W, cx + rx + 1)
    t = max(0, cy - ry)
    d = min(H, cy + ry + 1)
    if not (r - l >= 3 and d - t >= 3):
        return [0.0] * 18
    rim = max(6, round((rx + ry) * 0.64))
    u = max(0, l - rim)
    v = min(W, r + rim)
    p = max(0, t - rim)
    q = min(H, d + rim)
    ring = a[p:q, u:v]
    mask = np.zeros_like(ring)
    mask[t - p : d - p, l - u : r - u] = 1
    outer = 1 - mask
    edge = cv2.subtract(cv2.dilate(ring, None), cv2.erode(ring, None))
    outline = cv2.dilate(mask, np.ones((7, 7), "uint8")) * outer
    light, std = cv2.meanStdDev(ring, mask=outer)
    light = light.item()
    std = std.item()
    texture = illumination(edge, outer)
    contact = illumination(edge, outline)
    center = a[t:d, l:r]
    lo, hi, *_ = cv2.minMaxLoc(center)
    contrast = max(abs(hi - light), abs(light - lo))
    span = hi - lo
    isolation = (
        illumination(
            cv2.inRange(
                cv2.absdiff(ring, light), max(13.0, min(45.0, contrast * 0.44)), 255
            ),
            outline,
        )
        / 255.0
    )
    dark = light - lo
    fine = illumination(edge, mask)
    samples = []
    stays = []
    new = []
    travel = []
    strength = []
    radius = min(5, max(2, W // 384))
    center_sd = cv2.meanStdDev(center)[1].item()
    for prev in clips:
        left = max(0, l - radius)
        top = max(0, t - radius)
        bigger = prev[top : min(H, d + radius), left : min(W, r + radius)]
        _, _, (i, j), _ = cv2.minMaxLoc(
            cv2.matchTemplate(bigger, center, cv2.TM_SQDIFF)
        )
        dx = left + i - l
        dy = top + j - t
        candidate = bigger[j : j + d - t, i : i + r - l]
        change = cv2.absdiff(candidate, center)
        norm = cv2.norm(candidate, center, cv2.NORM_L2) / math.sqrt(center.size)
        peak = cv2.minMaxLoc(change)[1]
        avg = cv2.mean(change)[0]
        prior_span = cv2.minMaxLoc(candidate)
        extent = prior_span[1] - prior_span[0]
        moved = math.hypot(dx, dy)
        around = unit(1.63 - moved * 0.55)
        same = (
            unit((0.67 - norm / max(10.0, center_sd)) / 0.42)
            * unit((23.0 - norm) / 14.5)
            * unit((0.9 - abs(extent - span) / max(span, 22)) / 0.6)
        )
        literal = unit((7.0 - norm) / 5.0) * unit((31.0 - peak) / 18.0)
        samples.append(max(same, literal) * around)
        stays.append(max(same, literal))
        new.append(unit((peak - 9.0) / 22.0) * unit((norm - 1.6) / 4.2))
        travel.append(moved)
        strength.append(peak)
    if not clips:
        return [
            light,
            std,
            texture,
            contact,
            contrast,
            span,
            isolation,
            dark,
            fine,
            *[0.0] * 9,
        ]
    return [
        light,
        std,
        texture,
        contact,
        contrast,
        span,
        isolation,
        dark,
        fine,
        len(clips),
        samples[0],
        samples[-1],
        sum(samples) / len(samples),
        sum(stays) / len(stays),
        max(new),
        sum(new) / len(new),
        min(travel),
        max(strength),
    ]


def comparable(x, y):
    return max(x[3], y[3]) <= 3.5 * max(2, min(x[3], y[3])) and max(
        x[4], y[4]
    ) <= 3.5 * max(2, min(x[4], y[4]))


class Evidence:
    def __init__(self):
        self.first = None
        self.past = deque(maxlen=13)
        self.weak = deque(maxlen=2)

    def observe(self, img, day, sparse, objects, native, ratings):
        a, sx, sy = project_gray(img)
        H, W = a.shape
        full = img.shape[1]
        m = self.past
        if m and (
            m[-1].shape != a.shape
            or cv2.mean(cv2.absdiff(a[::14, ::14], m[-1][::14, ::14]))[0] > 28
        ):
            self.first = None
            m.clear()
            self.weak.clear()
        before = []
        for lag in (1, 3, 7, 13):
            if len(m) >= lag:
                before.append(m[-lag])
        if self.first is not None and (len(m) > 1 and self.first is not before[-1]):
            before.append(self.first)
        main = []
        others = []
        recent = []
        data = list(day)
        for b in sparse:
            if b[0] >= 0.33 and (not any((agrees(b, p) for p in day))):
                data.append(b)
        for b in data:
            if b[0] < 0.16:
                continue
            raw = proximity(b, sparse)
            risk = vehicle(b, objects)
            f = extract(a, b, before, sx, sy)
            main.append([*b[-4:], b[0], raw, risk, max(b[3:]) * 640.0 / full, *f])
        for f, scores in zip(native, ratings, strict=True):
            P, Q, R, S = map(float, scores)
            best = 0.35 * P + 0.125 * Q + 0.325 * R + 0.2 * S
            conf = unit(0.49 + best * 0.113)
            if max(P, R) < -1 and best < -1.5:
                continue
            b = [conf, *map(float, f[:4])]
            risk = vehicle(b, objects)
            net = proximity(b, day)
            anchor = proximity(b, sparse)
            near, moved, same = support(b, self.weak, 640.0 / full)
            if conf > 0.32 and risk < 0.5:
                recent.append(b)
            if best < -2:
                continue
            steady = (
                extract(a, b, before, sx, sy)
                if best > -0.15 or net > 0.25
                else [0.0] * 18
            )
            others.append(
                [*f, P, Q, R, S, net, anchor, risk, near, moved, same, *steady]
            )
        self.weak.append(recent)
        m.append(a)
        if self.first is None:
            self.first = a
        return (main, others)
