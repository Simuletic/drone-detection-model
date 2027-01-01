# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Fast checks on a candidate crop. The only required input is the present image and box.
Measurements use original 8-bit RGB camera sampling in BGR order. No truth, filename, absolute
camera geometry or future frames. The optional region is specified by the installer.
"""

from math import ceil

import cv2
import numpy as np


def measurements(image, box):
    _, x, y, w, h = box
    height, width = image.shape[:2]
    radius = max(4, min(160, ceil(max(w, h) * 0.78)))
    l = max(0, round(x) - radius)
    t = max(0, round(y) - radius)
    r = min(width, round(x) + radius + 1)
    b = min(height, round(y) + radius + 1)
    patch = image[t:b, l:r]
    if min(patch.shape[:2]) < 3:
        return [0.0] * 7
    lum = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dx, dy = (max(w * 0.52, 1.8), max(h * 0.52, 1.8))
    x0 = max(0, int(x - l - dx))
    y0 = max(0, int(y - t - dy))
    x1 = min(r - l, ceil(x - l + dx + 1))
    y1 = min(b - t, ceil(y - t + dy + 1))
    core = np.s_[y0:y1, x0:x1]
    if lum[core].size < 3:
        return [0.0] * 7
    edge = cv2.magnitude(cv2.Sobel(lum, 5, 1, 0), cv2.Sobel(lum, 5, 0, 1)) * 0.25
    high = np.abs(lum - cv2.GaussianBlur(lum, (5, 5), 1.2))

    def strong(a):
        u = a[core].ravel()
        n = min(len(u), max(3, round(0.045 * len(u))))
        return float(np.mean(np.partition(u, -n)[-n:]))

    v = lum[core]
    outside = np.ones(lum.shape, bool)
    outside[core] = False
    ring = lum[outside]
    if len(ring) < 3:
        ring = lum.ravel()
    mid = float(np.median(ring))
    excursion = strong(np.abs(lum - mid))
    sharp = strong(edge)
    detail = strong(high)
    clutter = float(np.mean(np.abs(ring - mid)))
    width720 = max(w, h) * 1280 / width
    return [
        width720,
        sharp,
        detail,
        excursion,
        clutter,
        float(v.max() - v.min()),
        float(v.mean()) - mid,
    ]


def evidence(z):
    size, edge, detail, peak, texture, spread, offset = z
    return min(edge, max(peak, 0.74 * spread), 5.0 * detail) * min(1.0, size / 5.0)


def region(box, width, height, horizon):
    """Optional operator-defined polygon, normalized to 0..1. No test skylines are supplied."""
    return (
        horizon is None
        or cv2.pointPolygonTest(
            np.asarray(horizon, np.float32), (box[1] / width, box[2] / height), False
        )
        >= 0
    )
