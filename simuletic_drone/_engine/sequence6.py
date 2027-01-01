# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Short causal proposal histories. All rectangles describe the current exposure."""

import math
from collections import deque

import numpy as np

from .recurring4 import sat


def features(z):
    if not len(z):
        return np.empty((0, 47), dtype=np.float32)
    a = z.astype("float32")
    b = np.hstack([a[:, 4:15], a[:, 17:22], a[:, 23:]])
    ar = np.log(np.maximum(1.0, a[:, 2]) / np.maximum(1.0, a[:, 3]))
    c = np.log1p(a[:, 17])
    e = np.maximum(0.0, a[:, 27] * 0.44 + 0.56 * a[:, 28])
    spread = (e / (6 + np.maximum(0.0, a[:, 24]))).clip(0.0, 7.0)
    extra = np.stack([ar, c, spread, a[:, 22] > 0], axis=1)
    return np.concatenate([b, extra], axis=1).astype("float32")


class History:
    def __init__(self):
        self.previous = deque(maxlen=6)

    def advance(self, z):
        if len(z) and (not z[0, 22]):
            self.previous.clear()
        out = []
        this = []
        for row in z:
            x, y, w, h, watch, wide, sparse, day = row[:8]
            score = max(watch, sparse, day, wide * 0.86)
            base = max(watch, day, sparse)
            size = max(w, h, 3.0)
            spread = max(w * 0.7, 6.0)
            best = [(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)] * 3
            peak = last = slow = background = near = hot = run = predict = 0.0
            for lag, arr in enumerate(reversed(self.previous), 1):
                for u, v, sw, sh, s, stable, vx, vy, count, validspeed in arr:
                    dx = x - u
                    dy = y - v
                    dist = math.hypot(dx, dy)
                    if dist > lag * max(46.0, size * 2.9):
                        continue
                    swt = max(sw, sh, 3.0)
                    ratio = min(size, swt) / max(size, swt)
                    if ratio < 0.31:
                        continue
                    ratio = sat((ratio - 0.26) / 0.46)
                    frame = max(8.0, 0.68 * size + 0.32 * swt)
                    close = sat(1.7 - dist / (2.2 * frame * lag + 5 * lag))
                    fixed = sat((size * 0.25 + 2.6 - dist) / (size * 0.2 + 1.6))
                    drift = sat((dist - 0.75) / (frame * 0.21 + 1.3))
                    fixedscore = fixed * ratio * s
                    if lag >= 3:
                        background = max(background, stable * fixedscore)
                        slow = max(slow, fixedscore)
                    if lag > 3:
                        continue
                    rank = s * close * ratio
                    peak = max(peak, rank)
                    residual = math.hypot(dx - lag * vx, dy - lag * vy)
                    velocity = validspeed * sat(
                        1.46 - residual / (lag * (3.25 + 0.4 * frame + 0.19 * dist))
                    )
                    q = rank * (0.68 + 0.21 * velocity + 0.11 * fixed)
                    if q > best[lag - 1][0]:
                        best[lag - 1] = (
                            q,
                            rank,
                            fixedscore,
                            drift,
                            velocity,
                            dx / lag,
                            dy / lag,
                            count,
                        )
            pick = max(best[0], tuple([0.75 * best[1][0], *best[1][1:]]))
            q, rank, fixed, drift, velocity, vx, vy, count = pick
            repeated = float(score >= 0.17 and q >= 0.11)
            run = min(6.0, 1.0 + (count if repeated else 0.0))
            earlier = max(best[1][1], best[2][1])
            glide = rank * velocity * drift
            broad = max((b[1] * b[3] for b in best), default=0.0)
            a = max((b[1] * b[3] * b[4] for b in best), default=0.0)
            out.append(
                [
                    best[0][1],
                    earlier,
                    peak,
                    fixed,
                    broad,
                    slow,
                    background,
                    glide,
                    a,
                    run / 6.0,
                    q,
                    rank * velocity,
                ]
            )
            if score > 0.047:
                this.append(
                    (x, y, w, h, score, max(row[8], row[10]), vx, vy, run, repeated)
                )
        self.previous.append(this)
        return np.concatenate(
            [z, np.asarray(out, dtype=np.float64).reshape(-1, 12)], axis=1
        )


def extend(rows, idx, z):
    parts = []
    eye = History()
    place = None
    bounds = np.searchsorted(idx[:, 0], np.arange(len(rows) + 1))
    for row, start, end in zip(rows, bounds[:-1], bounds[1:], strict=True):
        if row.get("site") != place:
            place = row["site"]
            eye = History()
        parts.append(eye.advance(z[start:end]))
    return np.concatenate(parts)


def grade(z, net):
    if not len(z):
        return np.zeros(0)
    x = features(z)
    if "use" in net:
        x = x[:, net["use"]]
    v = np.clip(
        (x - np.asarray(net["mean"], dtype="float32"))
        / np.asarray(net["std"], dtype="float32"),
        -5.0,
        5.0,
    )
    for i, layer in enumerate(net["layers"]):
        v = v @ np.asarray(layer["w"], dtype="float32") + np.asarray(
            layer["b"], dtype="float32"
        )
        if i + 1 < len(net["layers"]):
            v = np.maximum(0.0, v)
    return 1 / (1.0 + np.exp(-np.clip(v.ravel(), -24.0, 24.0)))
