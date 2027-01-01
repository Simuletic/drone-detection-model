# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Compare translation inside a proposal with the surrounding sky over two time spans.
No fitted parameters. The 48px crops all refer to the current box centre.
"""

from math import hypot, sqrt

import cv2
import numpy as np


def clamp(x):
    return min(1.0, max(0.0, x))


def sums(a, side):
    p = cv2.integral(a, sdepth=cv2.CV_64F)
    return p[side:, side:] + p[:-side, :-side] - p[side:, :-side] - p[:-side, side:]


def surface(cur, prev, side):
    a = 24 - side // 2
    slice0 = cur[a : 48 - a, a : 48 - a]
    b = prev[a - 8 : 56 - a, a - 8 : 56 - a]
    count = side * side
    z = sums(b, side)
    energy = sums(b * b, side)
    diff = slice0.sum(dtype=np.float64) - z
    cost = (
        energy
        + (slice0 * slice0).sum(dtype=np.float64)
        - 2.0 * cv2.matchTemplate(b, slice0, cv2.TM_CCORR).astype("d")
    )
    return (cost, diff)


def compare(c, p, C):
    u, v = surface(c, p, 18)
    w, z = surface(c, p, 32)
    a = np.maximum(0, (u - v * v / 324.0) / 324.0)
    y = np.maximum(0, (w - u - (z - v) ** 2 / 700.0) / 700.0)
    r = np.unravel_index(y.argmin(), y.shape)
    m = np.unravel_index(a.argmin(), a.shape)
    joint = a / (C[0] + 3.0) ** 2 + y / (C[1] + 3.0) ** 2
    j = np.unravel_index(joint.argmin(), joint.shape)
    d = hypot(r[0] - m[0], r[1] - m[1])
    speed = hypot(r[0] - 8, r[1] - 8)
    noise = sqrt(y[r])
    lack = sqrt(a[j]) / (C[0] + 2.0)
    relative = sqrt(a[r]) / (C[0] + 3.0)
    bias = abs(float(v[j]) / 324.0 - (z[j] - v[j]) / 700.0)
    fixed = sqrt(a[8, 8]) / (C[0] + 2.0)
    cfit = clamp(1.13 - 1.42 * lack)
    bfit = clamp(1.14 - 1.7 * sqrt(y[j]) / (C[1] + 2.0))
    coherent = min(cfit, bfit) * clamp((C[1] - 1.0) / 6.0)
    advect = min(coherent, clamp(speed / 2.5)) * clamp(1.23 - 0.23 * d)
    excess = clamp(
        (max(sqrt(a[j]), sqrt(a[r]) * 0.6) - 1.2 * noise - 1.0) / (C[0] + 2.0)
    )
    return (
        coherent,
        advect,
        excess,
        clamp(relative),
        clamp(fixed),
        clamp(bias / (C[0] + 4.0)),
        clamp(lack),
    )


ring = np.ones((32, 32), bool)
ring[7:25, 7:25] = False


def measure(x):
    c, p, t = x.astype("f") - 128.0
    center = c[15:33, 15:33]
    R = c[8:40, 8:40][ring]
    a, b = (float(center.std()), float(R.std()))
    now = compare(c, p, (a, b))
    then = compare(c, t, (a, b))
    energy = cv2.Laplacian(cv2.GaussianBlur(c, (3, 3), 0.65), cv2.CV_32F)
    inner = energy[15:33, 15:33]
    inside = float(np.sqrt((inner**2).mean()))
    outside = float(np.sqrt((energy[8:40, 8:40][ring] ** 2).mean()))
    dc = float(abs(center - float(R.mean())).max())
    sharp = clamp((inside - 1.12 * outside) / (2.0 + 0.1 * a))
    lift = clamp((dc - b * 1.65 - 4.0) / (18.0 + b))
    return (*now, *then, sharp, lift, a, b, inside, outside, dc)


labels = ("joins", "drifts", "extra", "residue", "fixedChange", "tone", "novel")
names = tuple((suf + "_" + k for suf in ("recent", "long") for k in labels)) + (
    "sharpRise",
    "island",
    "centerStd",
    "ringStd",
    "edgeStd",
    "outsideStd",
    "centerPeak",
)


def features(x):
    values = np.asarray([measure(p) for p in x], np.float32).reshape(-1, len(names))
    return values
