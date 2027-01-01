# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal spatial/temporal rescoring. Ground-truth labels do not appear in the API."""

from collections import deque

import numpy as np

from .flight import near
from .scenery import Nearby
from .union import agrees, pool


class Evidence:
    def __init__(self):
        self.local = Nearby()
        self.past = deque(maxlen=4)

    def build(self, im, parts, flow, recipe, still=False, refresh=True):
        if still:
            self.past.clear()
        if refresh:
            self.local.start(im, not still)
        valid = self.local.valid
        z = pool(parts, recipe.get("power", 1), 0.012, 8, recipe.get("weights"))
        flow = [b for b in flow[:10] if b[0] > 0.042]
        combined = []
        for b in z:
            other = next((d for d in flow if agrees(b, d)), None)
            combined.append((b, b[0], other[0] if other else 0))
        for d in flow:
            if d[0] > 0.16 and (not any((agrees(b, d) for b in z))):
                combined.append((d, 0.0, d[0]))
        now = []
        res = []
        for b, s, t in combined:
            if max(s, t) < 0.023 or min(b[3:]) < 1.5:
                continue
            sky, smooth, active, moving, flat, clutter = self.local.inspect(b)
            support = 0.0
            quiet = 0.0
            count = 0.0
            for lag, ps in enumerate(reversed(self.past), 1):
                seen = stationary = False
                for p in ps:
                    if not near(b, p, 2.1 * lag**0.47):
                        continue
                    value = p[0] * 0.79 ** (lag - 1)
                    support = max(support, value)
                    if p[0] >= 0.16:
                        seen = True
                    drift = (p[1] - b[1]) ** 2 + (p[2] - b[2]) ** 2
                    if drift <= max(2.6, 0.035 * b[3] * b[3]) and p[0] > 0.06:
                        stationary = True
                count += seen
                quiet += stationary
            evidence = max(s, (0.34 + 0.4 * sky) * t * max(0.35, active))
            if evidence > 0.055:
                now.append([evidence, *b[1:5]])
            res.append(
                [
                    s,
                    *b[1:5],
                    t,
                    sky,
                    smooth,
                    active,
                    moving,
                    flat,
                    clutter,
                    support,
                    min(1.0, quiet * 0.38),
                    float(valid),
                    min(count * 0.5, 1.0),
                ]
            )
        self.past.append(now)
        return res


def decide(X, c):
    """Monotonic weighted evidence. These are ranks, not probability estimates."""
    if not len(X):
        return np.empty(0, dtype=np.float32)
    (
        s,
        x,
        y,
        w,
        h,
        t,
        sky,
        smooth,
        active,
        moving,
        flat,
        clutter,
        prior,
        quiet,
        valid,
        count,
    ) = X.T

    def sat(z):
        return np.minimum(1.0, np.maximum(0.0, z))

    local = active * (0.68 + 0.32 * smooth)
    history = sat((prior - 0.08) / 0.41)
    reliability = valid * (
        0.05 + 0.95 * sat(0.89 * local + 0.38 * sky * moving + 0.24 * np.sqrt(t))
    )
    gain = (
        c.get("object", 0.0) * np.sqrt(t) * (0.17 + 0.83 * active)
        + c.get("change", 0.0) * local
    )
    gain += c.get("open", 0.0) * sky * active
    gain += c.get("memory", 0.0) * history * (0.13 + 0.87 * reliability)
    if c.get("consistent", 0.0):
        gain += c["consistent"] * count * reliability
    gain -= (
        c.get("lone", 0.0)
        * (1 - history)
        * sat((0.55 - s) / 0.29)
        * (0.98 - 0.57 * reliability)
    )
    gain -= (
        c.get("fixed", 0.0)
        * (1.0 - moving)
        * (0.34 + 0.66 * quiet)
        * sat((0.91 - s) / 0.41)
    )
    gain -= c.get("crowded", 0.0) * clutter * (1.0 - 0.7 * history)
    gain -= c.get("stable", 0.0) * quiet * sat((0.76 - s) / 0.32) * (1 - 0.68 * active)
    score = np.log(np.maximum(s, 1e-05)) - np.log(np.maximum(1.0 - s, 1e-05))
    score += valid * gain + c.get("sky", 0.0) * sky
    focus = 1.0 / (1.0 + np.exp(-score))
    if c.get("rescue", 0.0):
        value = (
            t
            * (0.22 + 0.78 * active)
            * (0.14 + 0.86 * sky)
            * (0.27 + 0.73 * sat(history + 0.51 * count))
            * (1.0 - 0.83 * clutter)
        )
        focus = np.maximum(focus, sat(c["rescue"] * value))
    if c.get("recover", 0.0):
        value = t * local * history * sat(s / 0.16) * (0.96 - 0.69 * clutter)
        focus = np.maximum(focus, sat(c["recover"] * value))
    return np.round(focus, 7)


def ranked(x, c):
    if not len(x):
        return []
    a = np.asarray(x, dtype="float32")
    score = decide(a, c)
    return sorted(np.column_stack([score, a[:, 1:5]]).tolist(), reverse=True)
