# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Optical contrast cues on patches as seen by pixel17.History. No trained parameters."""

import cv2
import numpy as np


def vectors(x):
    """Use a central response compared with the eight directions around it at several radii."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if not len(x):
        return np.empty((0, 10), np.float32)
    assert x.shape[1:] == (3, 48, 48)
    c = x[:, 0]
    h = np.s_[:, 13:35, 13:35]
    near = x[:, 1] - c
    far = x[:, 2] - c

    def top(m, n=3):
        y = m.reshape(len(m), -1)
        return np.mean(np.partition(y, y.shape[1] - n, axis=1)[:, -n:], axis=1)

    def blur(a, k):
        return cv2.blur(np.ascontiguousarray(a).reshape(-1, 48), (k, k)).reshape(
            c.shape
        )

    def motions(m):
        a = np.abs(m - np.median(m[:, ::3, ::3], axis=(-2, -1))[:, None, None])
        u = top(a[h], 7)
        ring = a[:, ::2, ::2].mean((-1, -2))
        return np.maximum(0.0, u - 2.25 * ring)

    nd = motions(near)
    fd = motions(far)
    core = c[h]
    ring = cv2.rectangle(np.ones((48, 48), np.uint8), (11, 11), (36, 36), 0, -1).astype(
        bool
    )
    rms = np.std(c[:, ring], axis=1)
    vals = []
    direction = []
    lap = []
    for rad, k in ((3, 1), (6, 3), (10, 5)):
        q = blur(c, k) if k > 1 else c
        inner = q[h]
        d = round(rad * 0.73)
        signs = 0
        diff = []
        for i, j in [(0, rad), (d, d), (rad, 0), (d, -d)]:
            p = inner - q[:, 13 + i : 35 + i, 13 + j : 35 + j]
            t = inner - q[:, 13 - i : 35 - i, 13 - j : 35 - j]
            diff.append(
                np.sign(p + t) * np.maximum(0.0, np.minimum(p, t))
                + np.sign(p + t) * np.maximum(0.0, np.minimum(-p, -t))
            )
        u, v, w, t = np.sort(np.stack(diff, -1), -1).transpose(3, 0, 1, 2)
        compact = np.maximum(v, -w).clip(0)
        vals.append(top(compact, 3))
        direction.append(top(np.maximum(t, -u), 3))
        lap.append(top(np.abs(inner - blur(c, 2 * rad + 1)[h]), 3))
    strength = np.maximum.reduce(vals)
    acuity = top(np.abs(core - blur(c, 5)[h]), 5)
    return np.stack(
        [
            strength,
            np.maximum.reduce(direction),
            np.maximum.reduce(lap),
            nd,
            fd,
            acuity,
            rms,
            *vals,
        ],
        1,
    )


def describe(x):
    return (
        np.concatenate([vectors(x[i : i + 192]) for i in range(0, len(x), 192)])
        if len(x)
        else vectors(x)
    )
