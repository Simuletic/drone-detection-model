# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal fusion of spatial and temporal detections. No track initialization or example-dependent adjustments."""

import math
from collections import deque

from .union import agrees, pool


def near(a, b, dist=2.3):
    x, y, w, h = a[-4:]
    u, v, p, t = b[-4:]
    return (
        max(w, p) < 3.3 * max(1, min(w, p))
        and max(h, t) < 3.3 * max(1, min(h, t))
        and (
            (x - u) ** 2 + (y - v) ** 2
            <= (dist * max(7.0, (w + p) / 2, (h + t) / 2)) ** 2
        )
    )


def sigmoid(s):
    return 1 / (1 + math.exp(min(18, -s)))


def logodds(s):
    return math.log((s + 1e-06) / (1.000001 - s))


class Combine:
    def __init__(self, cfg):
        self.c = cfg
        self.tail = deque(maxlen=4)

    def reset(self):
        self.tail.clear()

    def step(self, parts, moving, still=False):
        if still:
            self.reset()
        c = self.c
        out = []
        bxs = pool(
            parts, c.get("power", 1.0), c.get("least", 0.016), 7, c.get("weights")
        )
        flow = [b for b in moving[:7] if b[0] >= 0.018]
        selected = []
        kept = []
        for b in bxs:
            a = next((d for d in flow if agrees(b, d)), None)
            selected.append((b, b[0], a[0] if a else 0))
        if c.get("separate"):
            for a in flow:
                if a[0] >= 0.13 and (not any((agrees(a, b) for b in bxs))):
                    selected.append((a, 0.0, a[0]))
        for b, s, t in selected:
            log = logodds(max(0.001, s))
            ev = c.get("motion", 0.0)
            prior = 0.0
            voted = 0
            station = 0
            past = []
            sp = c.get("radius", 2.4)
            for lag, frame in enumerate(reversed(self.tail), 1):
                close = [p for p in frame if near(b, p, sp * lag**0.44)]
                if not close:
                    continue
                level = max((d[0] for d in close))
                past.append((lag, level))
                if level > c.get("nearmin", 0.17):
                    voted += 1
                if any(
                    (
                        (b[1] - p[1]) ** 2 + (b[2] - p[2]) ** 2
                        < max(2.5, 0.04 * b[3] * b[3])
                        for p in close
                    )
                ):
                    station += 1
                prior = max(prior, level * 0.83 ** (lag - 1))
            if self.tail and (not still):
                log += ev * min(1.0, math.sqrt(t / 0.65))
                if t < 0.055:
                    log -= (
                        c.get("static", 0.0)
                        * min(1.0, 0.32 + 0.34 * station)
                        * min(1.0, max(0.0, (0.85 - s) * 2.65))
                    )
                if t > 0.14 and s > 0.018:
                    log = max(
                        log,
                        c.get("blend", 0.0) * logodds(min(0.88, t))
                        + (1 - c.get("blend", 0.0)) * logodds(s),
                    )
                if s == 0:
                    log = logodds(t) - c.get("separate", 20)
                evidence = sigmoid(log)
                if prior and c.get("track", 0):
                    if t > 0.055 or s > 0.1:
                        log += (
                            c["track"]
                            * max(0.0, min(1.0, (prior - 0.11) / 0.46))
                            * (1.0 if t > 0.065 else 0.42)
                        )
                    if t > 0.11 and voted >= 1 and (s > 0):
                        log = max(
                            log,
                            logodds(max(1e-05, prior))
                            + math.log(max(1e-05, c.get("carry", 0.0))),
                        )
                if voted == 0 and c.get("lone", 0) and (s < 0.54):
                    log -= c["lone"]
            else:
                evidence = s
            if s > 0 or t > 0:
                kept.append([evidence, *b[1:5]])
            if log > -9:
                out.append([round(sigmoid(log), 7), *b[1:5]])
        self.tail.append(kept)
        return sorted(out, reverse=True)
