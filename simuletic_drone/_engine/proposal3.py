# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Per-proposal spatiotemporal signals. No learned dependence on absolute coordinates or camera identity."""

import math
from collections import deque

import cv2
import numpy as np

from .appearance import clip
from .motionfusion import local_motion, support, vehicle
from .union import agrees


def squish(v):
    return v / (1.0 + v)


def boundary_measure(b, g, img, frames):
    H, W = g.shape
    x, y, w, h = b[-4:]
    u = int(round(x))
    v = int(round(y))
    rx = max(3, round(0.61 * w))
    ry = max(3, round(0.66 * h))
    ax = max(rx + 9, round(2.2 * rx))
    ay = max(ry + 9, round(2.23 * ry))
    l = max(0, u - ax)
    r = min(W, u + ax + 1)
    t = max(0, v - ay)
    d = min(H, v + ay + 1)
    a = max(l, u - rx)
    c = min(r, u + rx + 1)
    e = max(t, v - ry)
    f = min(d, v + ry + 1)
    if c - a < 3 or f - e < 3 or min(r - l, d - t) < 8:
        return [0.0] * 23
    tile = g[t:d, l:r]
    roi = np.s_[e - t : f - t, a - l : c - l]
    edge = cv2.subtract(cv2.dilate(tile, None), cv2.erode(tile, None))
    outer = np.ones_like(tile)
    outer[roi] = 0
    hue = cv2.mean(img[t:d, l:r], mask=outer)
    mean, std = cv2.meanStdDev(tile, mask=outer)
    mean = mean.item()
    std = std.item()
    texture = cv2.mean(edge, mask=outer)[0]
    near = cv2.dilate(1 - outer, np.ones((7, 7), np.uint8)) * outer
    contact = cv2.mean(edge, mask=near)[0]
    smooth = cv2.GaussianBlur(tile, (3, 3), 0.65)
    middle = smooth[roi]
    local = cv2.mean(middle)[0]
    low, high, _, _ = cv2.minMaxLoc(middle)
    swing = max(mean - low, high - mean)
    dark = mean - low
    bright = high - mean
    threshold = max(13, min(60, swing * 0.39))
    hot = cv2.inRange(cv2.absdiff(smooth, mean), threshold, 255)
    inside = cv2.mean(hot[roi])[0] / 255.0
    outside = cv2.mean(hot, mask=outer)[0] / 255.0
    border = cv2.mean(hot, mask=near)[0] / 255.0
    rich = cv2.mean(edge[roi])[0]
    sharp = cv2.minMaxLoc(edge[roi])[1]
    fine = cv2.minMaxLoc(cv2.absdiff(tile, cv2.GaussianBlur(tile, (7, 7), 1.25))[roi])[
        1
    ]
    sky = (
        clip((19.0 - texture) / 13)
        * clip((mean - 60) / 65)
        * clip((hue[0] - hue[2] + 26) / 20)
    )
    static = still = close = corr = 0.0
    nmatch = 0.0
    if len(frames) >= 2:
        hi = max(0, e - 1)
        hj = min(H, f + 1)
        wi = max(0, a - 1)
        wj = min(W, c + 1)
        center = g[hi:hj, wi:wj]
        var = cv2.meanStdDev(center)[1].item()
        margin = max(2, min(6, round(W / 465)))
        lt = max(0, wi - margin)
        top = max(0, hi - margin)
        for lag in (1, 4, 10, 19):
            if lag >= len(frames):
                continue
            nmatch += 1.0
            old = frames[-lag - 1][top : min(H, hj + margin), lt : min(W, wj + margin)]
            ds, _, (x1, y1), _ = cv2.minMaxLoc(
                cv2.matchTemplate(old, center, cv2.TM_SQDIFF)
            )
            nearimg = old[y1 : y1 + center.shape[0], x1 : x1 + center.shape[1]]
            dist = math.hypot(x1 + lt - wi, y1 + top - hi)
            rms = math.sqrt(max(0.0, ds) / center.size)
            absdiff = cv2.absdiff(center, nearimg)
            peak = cv2.minMaxLoc(absdiff)[1]
            value = clip((0.63 - rms / max(6.0, var)) / 0.45) * clip(
                (17.0 - rms) / 10.0
            )
            value = max(
                value, clip((5.5 - rms) / 3.3) * clip((28.0 - peak) / 18.0)
            ) * clip((margin + 1.0 - dist) / max(1.0, margin * 0.65))
            if lag >= 4:
                static = max(static, value)
            else:
                close = value
            corr = max(corr, clip((0.47 - rms / max(10.0, var)) / 0.36))
            still += value
    return [
        sky,
        mean,
        std,
        texture,
        contact,
        hue[0] - hue[2],
        hue[1] - 0.5 * (hue[0] + hue[2]),
        dark,
        bright,
        local - mean,
        rich,
        sharp,
        fine,
        inside,
        outside,
        border,
        static,
        close,
        corr,
        still / max(1, nmatch),
        nmatch,
        max(w, h) * 640.0 / W,
        math.log(max(0.1, min(w / h, 10))),
    ]


TAGS = ("b", "c", "5", "residual", "high")


def candidates(obs, high=True):
    items = []
    for j, k in enumerate(TAGS):
        if k == "high" and (not high):
            continue
        score = [0.013, 0.013, 0.013, 0.037, 0.225][j]
        for b in obs[k][:36]:
            if b[0] < score or min(b[3:]) < 1.5:
                continue
            items.append(
                (
                    b[0] * (0.26 if k == "high" else 0.72 if k == "residual" else 1.0),
                    j,
                    b,
                )
            )
    groups = []
    for s, j, b in sorted(items, reverse=True):
        for lead, scores, boxes in groups:
            if agrees(b, lead):
                if not scores[j]:
                    scores[j] = b[0]
                    boxes.append((s, b))
                break
        else:
            if len(groups) >= 30:
                continue
            scores = [0.0] * 5
            scores[j] = b[0]
            groups.append((b, scores, [(s, b)]))
    rows = []
    for leader, scores, boxes in groups:
        v = max(scores[0], scores[1], scores[2])
        if (
            v < 0.019
            and scores[3] < 0.075
            and (scores[4] < 0.49)
            and (sum((t > 0 for t in scores)) < 2)
        ):
            continue
        if len(boxes) == 1:
            g = leader[1:]
        else:
            n = sum((s * s for s, b in boxes))
            g = [sum((s * s * b[i] for s, b in boxes)) / n for i in range(1, 5)]
        strength = max(math.sqrt(v), scores[3] ** 0.66, 0.72 * scores[4])
        rows.append(([strength, *g], scores))
    return rows


class History:
    def __init__(self, high=True):
        self.frames = deque(maxlen=20)
        self.recent = deque(maxlen=2)
        self.high = high

    def feed(self, img, obs, baseline):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if self.frames and (
            self.frames[-1].shape != g.shape
            or cv2.absdiff(self.frames[-1][::16, ::16], g[::16, ::16]).mean() > 30.0
        ):
            self.frames.clear()
            self.recent.clear()
        self.frames.append(g)
        cands = candidates(obs, self.high)
        result = []
        scale = 640.0 / img.shape[1]
        for box, scores in cands:
            near, moved, same = support(box, self.recent, scale)
            risk = vehicle(box, obs["objects"])
            pixels = boundary_measure(box, g, img, self.frames)
            change = local_motion(box, self.frames)
            result.append(
                [*box[1:], *scores, risk, near, moved, same, *pixels, *change]
            )
        self.recent.append([b for b, s in cands if b[0] >= 0.165])
        regular = []
        for b in baseline:
            if b[0] < 0.16:
                regular.append([*b, *[0.0] * 30])
            else:
                regular.append(
                    [
                        *b,
                        *boundary_measure(b, g, img, self.frames),
                        *local_motion(b, self.frames),
                    ]
                )
        return (result, regular)


def features(rows):
    a = np.asarray(rows, dtype="float32")
    (
        b,
        c,
        p,
        r,
        s,
        g,
        f,
        t,
        i,
        sky,
        mean,
        std,
        texture,
        contact,
        blue,
        green,
        dark,
        bright,
        delta,
        rich,
        sharp,
        fine,
        inside,
        outside,
        border,
        static,
        close,
        corr,
        still,
        lags,
        width,
        aspect,
        peak,
        density,
        focus,
        outer,
        centerhot,
        background,
        emergence,
    ) = a[:, 4:].T
    peakdet = np.maximum(b, np.maximum(c, p))
    det = (b + c + p) / 3
    vv = a[:, 4:9]
    balanced = np.log1p(vv * 100.0) / 4.0

    def q(x, k):
        return np.clip(x / k, -2.5, 2.5)

    def y(x, k):
        return np.log1p(np.maximum(0.0, x)) * k

    factors = np.column_stack(
        [
            peakdet,
            det,
            (b > 0) * 0.33 + (p > 0) * 0.33 + (c > 0) * 0.33,
            peakdet * (r + s) * 0.5,
            g,
            f,
            t,
            i,
            sky,
            q(mean - 140.0, 100),
            q(std, 39),
            q(texture, 24),
            q(contact, 28),
            q(blue, 39),
            q(green, 24),
            q(dark, 101),
            q(bright, 101),
            q(delta, 42),
            q(rich, 50),
            q(sharp, 145),
            q(fine, 55),
            inside,
            outside,
            border,
            static,
            close,
            corr,
            still,
            (lags > 0).astype("float32"),
            q(np.log(np.maximum(1, width) / 13), 1.7),
            q(aspect, 0.9),
            q(peak, 92),
            y(density, 0.32),
            focus,
            y(outer, 0.5),
            centerhot,
            background,
            y(emergence, 0.31),
        ]
    )
    return np.ascontiguousarray(
        np.concatenate((balanced, vv, factors), 1), dtype=np.float32
    )
