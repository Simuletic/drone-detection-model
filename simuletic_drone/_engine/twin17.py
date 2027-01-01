# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Evidence shared by the independent camera head and existing flight proposals."""

from math import hypot

import numpy as np

from .align17 import signals
from .clearsky17 import context


def near(b, u):
    _, x, y, w, h = b
    _, a, t, p, q = u
    d = max(w, h)
    f = max(p, q)
    return (min(d, f) + 4) / (max(d, f) + 4) > 0.36 and hypot(a - x, t - y) < max(
        4.0, (d + f) * 0.39
    )


def encode(boxes, peaks, texture, width):
    result = []
    small = []
    score = [context(z) for z in texture]
    for b in boxes:
        scores = [(u[0], s) for u, s in zip(peaks, score) if near(b, u)]
        rank, ctx = max(scores, default=(0.0, 0.0))
        a = min(1.0, max(0.0, (max(b[3:]) - 19.0) / 23.0))
        signal = min(1.0, max(0.0, (rank - 0.09) * 1.95))
        result.append((rank, signal, ctx, max(a, signal), max(a, ctx * signal)))
    for i, (b, s) in enumerate(zip(peaks, score)):
        p, x, y, w, h = b
        if p < 0.22 or s < 0.2 or (not 1.65 <= min(w, h)) or (max(w, h) > 41):
            continue
        small.append((i, x, y, max(w, h), p, s, p * (0.5 + 0.5 * s)))
    return (np.asarray(result, "f").reshape(-1, 5), small)


def combine(X, local):
    cols = {k: X[:, j] for j, k in enumerate(signals)}
    rank, signal, ctx, agreement, verified = local.T
    result = dict(cols)
    result.update(
        dense=rank,
        point=signal,
        context=ctx,
        supported=agreement,
        verified=verified,
        independentTrack=cols["independent2"] * (0.52 + 0.48 * agreement),
        seenTwice=agreement * cols["pair"],
        rankAndPoint=agreement * cols["high"],
        trackVerified=cols["firm"] * (0.35 + 0.65 * verified),
        twoHeads=cols["high"] * 0.3 + cols["trusted"] * 0.2 + agreement * 0.5,
    )
    return result


resnames = ["peak", "smoothSky", "current", "best", "hover", "aligned", "moving"]


def filterboxes(cols, spec):
    sc = np.zeros(len(cols["rank"]), "d")
    sel = np.ones(len(sc), bool)
    for k, v in spec["limits"].items():
        sel &= cols[k] >= v
    for k, v in sorted(spec["weights"].items()):
        sc += cols[k].astype("d") * v
    return np.flatnonzero(sel & (sc >= spec["cut"])).tolist()


def merge(base, peaks, active, added):
    chosen = [base[i] for i in active]
    out = []
    for i in added:
        if not any((near(b, peaks[i]) for b in chosen)):
            out.append(i)
            chosen.append(peaks[i])
    return out
