# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Spatial evidence for thin connected structures, vegetation and stationary texture.
One reset per scene. No evaluation labels, empty-camera calibration, time look-ahead or site identifiers.
"""

from collections import deque

import cv2
import numpy as np

AX = np.linspace(-1.72, 1.72, 41, dtype=np.float32)
R = np.maximum(np.abs(AX[:, None]), np.abs(AX[None, :]))
INNER = R <= 0.45
FOCUS = R <= 0.31
SHELL = (R >= 0.72) & (R < 1.1)
OUTER = R >= 1.12
ALL = R >= 0.82
L = 22


def sample(im, x, y, w, h):
    dx = x[:, None] + np.maximum(6.0, w[:, None]) * AX[None, :]
    dy = y[:, None] + np.maximum(6.0, h[:, None]) * AX[None, :]
    X = (
        np.repeat(dx[:, None, :], len(AX), axis=1)
        .reshape(-1, len(AX))
        .astype("float32")
    )
    Y = (
        np.repeat(dy[:, :, None], len(AX), axis=2)
        .reshape(-1, len(AX))
        .astype("float32")
    )
    a = cv2.remap(im, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return a.reshape(-1, len(AX), len(AX), 3).astype("float32")


def through(mask, core):
    v = np.zeros((len(mask), 4), np.float32)
    for i, (m, c) in enumerate(zip(mask, core)):
        if not np.any(c):
            continue
        total, lab, stat, _ = cv2.connectedComponentsWithStats(m.astype("uint8"), 8)
        hist = np.bincount(lab[c], minlength=total)
        hist[0] = 0
        ind = int(hist.argmax())
        if not ind:
            continue
        count = hist[ind]
        coords = lab == ind
        length = np.max(R[coords])
        inner_n = max(1, c.sum())
        v[i] = (
            length,
            count / inner_n,
            stat[ind, 4] / max(count, 1),
            (coords & OUTER).sum() / max(count, 1),
        )
    return v


def spatial(im, x):
    q = sample(im, *x[:, :4].T)
    b, g, r = np.moveaxis(q, 3, 0)
    gray = 0.114 * b + 0.587 * g + 0.299 * r
    green = g - np.maximum(r, b)
    pale = 0.88 * g + 0.12 * r - b
    shell = np.median(gray[:, ALL], axis=1)
    offset = shell[:, None, None] - gray
    centre = offset[:, FOCUS]
    dark = np.maximum(np.sort(centre, axis=1)[:, -3], 0.0)
    light = np.maximum(-np.sort(centre, axis=1)[:, 2], 0.0)
    intensity = np.maximum(dark, light)
    z = offset * np.where(dark >= light, 1.0, -1.0).astype("float32")[:, None, None]
    mk = z >= np.maximum(5.0, intensity * 0.28)[:, None, None]
    main = mk & INNER
    out = through(mk, main)
    core = main.sum((1, 2))
    trunk = (green > 3.5) & (pale > 9.0)
    leaves = (green > -0.1) & (pale > 13.0)
    fraction = lambda a, mask: (a & mask).sum((1, 2)) / np.maximum(1, mask.sum((1, 2)))
    near = np.mean(trunk[:, SHELL], axis=1)
    far = np.mean(trunk[:, OUTER], axis=1)
    attach = np.std(gray[:, SHELL], 1)
    spread = np.std(gray[:, OUTER], 1)
    distract = mk[:, SHELL].mean(1)
    outskirts = mk[:, OUTER].mean(1)
    flat = np.abs(offset) < np.maximum(5.0, intensity * 0.108)[:, None, None]
    void = np.mean(flat[:, SHELL], axis=1)
    edges = (
        np.abs(np.diff(gray, axis=1))[:, :, :-1]
        + np.abs(np.diff(gray, axis=2))[:, :-1, :]
    )
    around = np.mean(
        edges[:, SHELL[:-1, :-1]] > np.maximum(6.0, intensity * 0.13)[:, None], axis=1
    )
    paint = np.std(q[:, INNER, :], axis=2)
    saturation = np.mean(paint > 8.0, axis=1)
    contrast = np.mean(z[:, FOCUS], axis=1)
    return np.column_stack(
        (
            out,
            near,
            far,
            fraction(leaves, main),
            fraction(trunk, main),
            core / INNER.sum(),
            attach,
            spread,
            distract,
            outskirts,
            void,
            around,
            saturation,
            contrast,
            dark,
            light,
        )
    )


class Support:
    def __init__(self):
        self.history = deque(maxlen=32)

    def augment(self, im, x):
        n = len(x)
        age = len(self.history)
        if not n:
            self.history.append(np.empty((0, 5), np.float32))
            return np.zeros((0, x.shape[1] + L), np.float64)
        z = spatial(im, x)
        measures = np.zeros((n, 3), float)
        here = np.column_stack([x[:, :4], np.max(x[:, 4:6], axis=1)])
        if age:
            prev = np.concatenate(self.history)
            if len(prev):
                dx = (here[:, 0, None] - prev[None, :, 0]) / np.maximum(
                    8.0, here[:, 2, None]
                )
                dy = (here[:, 1, None] - prev[None, :, 1]) / np.maximum(
                    7.0, here[:, 3, None]
                )
                scale = np.maximum(3.0, prev[None, :, 2]) / np.maximum(
                    3.0, here[:, 2, None]
                )
                far = dx**2 + dy**2
                sim = (scale >= 0.53) & (scale < 1.88)
                tight = (far < 0.18) & sim
                loose = (far < 2.8) & sim
                measures = np.column_stack(
                    (
                        tight.sum(1),
                        loose.sum(1),
                        (tight & (prev[None, :, 4] >= 0.39)).sum(1),
                    )
                )
        self.history.append(here)
        result = np.column_stack([x, z, measures])
        assert result.shape[1] == x.shape[1] + L and np.isfinite(result).all()
        return result
