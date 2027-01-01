# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal re-scoring. This layer can only accept boxes present on this frame."""

from collections import deque
from math import hypot

import numpy as np


def clip(a):
    return np.clip(a, 0.0, 1.0)


def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-np.clip(a, -30.0, 30.0)))


def features(boxes, optics, props, nets):
    b = np.asarray(boxes, dtype="f").reshape(-1, 5)
    z = np.asarray(optics, dtype="f").reshape(-1, 7)
    a = np.asarray(props, dtype="f").reshape(-1, 10)
    r = b[:, 0]
    size, edge, detail, peak, texture, span, offset = z.T
    compact, strong, contrast, now, then, sharp, rough, fine, mid, wide = a.T
    aspect = np.minimum(b[:, 3], b[:, 4]) / np.maximum(
        1.0, np.maximum(b[:, 3], b[:, 4])
    )
    isolated = clip(compact / (10 + 1.6 * rough + 0.37 * strong))
    detail0 = clip(
        np.minimum.reduce((edge, detail * 4, peak))
        / (22.0 + 0.34 * size + 0.9 * texture)
    )
    bright = clip(compact / (23.0 + rough * 1.1))
    tiny = clip((size - 3) / 10)
    shape = clip((aspect - 0.13) / 0.45)
    change = clip(
        (np.sqrt((now + 3) * (then + 3)) - 3) / (11.0 + 0.37 * strong + 0.55 * rough)
    )
    local = np.maximum(0.82 * clip(contrast / (28.0 + 2 * rough)), isolated)
    focus = 0.4 * detail0 + 0.6 * clip((sharp + fine * 0.45) / (10 + 0.42 * rough))
    rank = clip((r - 0.45) / 0.55)
    high = clip((r - 0.77) / 0.22)
    very = clip((r - 0.9) / 0.095)
    outline = clip((span + edge + peak) / (75.0 + 3 * texture))
    geometry = np.sqrt(shape * clip(size / 9))
    values = dict(
        rank=rank,
        high=high,
        very=very,
        isolated=isolated,
        detail=detail0,
        bright=bright,
        local=local,
        focus=focus,
        shape=shape,
        size=tiny,
        delta=change,
        outline=outline,
        aspect=geometry,
    )
    for name, p in nets.items():
        values[name] = sigmoid(np.asarray(p, "f") * 0.68)
    return values


class Support:
    """Summarize past proposals in image coordinates at 5 Hz. Never assume a target has to move."""

    def __init__(self):
        self.history = deque(maxlen=5)

    def step(self, boxes, width, features, still=False):
        if still:
            self.history.clear()
        if not boxes:
            if not still:
                self.history.append([])
            return np.zeros((0, 5), np.float32)
        new = []
        out = []
        for i, b in enumerate(boxes):
            rank, x, y, w, h = b
            scale = 1280.0 / width
            x *= scale
            y *= scale
            diameter = max(w, h) * scale
            local = float(
                0.31 * features["bright"][i]
                + 0.31 * features["detail"][i]
                + 0.38 * features["isolated"][i]
            )
            sig = 0.55 * float(features["rank"][i]) + 0.45 * local
            new.append((x, y, diameter, sig, rank, local))
            links = []
            vital = 0.0
            trace = []
            support = 0.0
            rh = 0
            for age, group in enumerate(reversed(self.history), 1):
                best = 0.0
                motion = None
                for xx, yy, sz, qual, raw, texture in group:
                    ratio = (min(sz, diameter) + 5) / (max(sz, diameter) + 5)
                    if ratio < 0.28:
                        continue
                    dist = hypot(xx - x, yy - y)
                    if dist > 51 * age + 0.7 * min(sz, diameter):
                        continue
                    link = min(1.0, ratio * 1.38) * min(
                        1.0, (19 * age + 0.64 * min(sz, diameter)) / (dist + 0.001)
                    )
                    trust = link * (0.57 + 0.43 * qual)
                    vital = max(vital, link * qual * (1.07 - 0.07 * age))
                    rh = max(
                        rh,
                        link
                        * min(1.0, max(0.0, (raw - 0.8) / 0.19))
                        * (1.05 - 0.05 * age),
                    )
                    if trust > best:
                        best = trust
                        motion = ((x - xx) / age, (y - yy) / age, trust, age)
                links.append(best)
                if motion:
                    trace.append(motion)
            stable = 0.0
            moving = 0.0
            for j, (u, v, c, t) in enumerate(trace):
                for a, d, z, gap in trace[j + 1 :]:
                    diff = hypot(u - a, v - d)
                    closeness = min(
                        1.0,
                        (2.0 + min(4.0, diameter * 0.18) + 0.21 * hypot(u, v))
                        / (diff + 0.01),
                    )
                    value = closeness * min(z, c) * (1.08 - 0.04 * gap)
                    stable = max(stable, value)
                    moving = max(moving, value * min(1.0, hypot(u + a, v + d) / 7.0))
            support = min(1.0, sum(links) / 2.45)
            out.append((vital, rh, support, stable, moving))
        if not still:
            self.history.append(new)
        return np.asarray(out, "f").reshape(-1, 5)


history_names = ["prior", "past_high", "persistence", "stable", "motion"]


def with_history(feature, hist):
    for k, t in zip(history_names, hist.T):
        feature[k] = t
    return feature


def weighted(feature, weights):
    total = 0.0
    for key, w in weights.items():
        total = total + float(w) * feature[key]
    return total


def decide(feature, profile):
    flags = np.zeros(len(feature["rank"]), bool)
    for action in profile["rules"]:
        score = weighted(feature, action["weights"])
        keep = score >= action["cut"]
        for k, minval in action.get("floor", {}).items():
            keep &= feature[k] >= minval
        flags |= keep
    return flags
