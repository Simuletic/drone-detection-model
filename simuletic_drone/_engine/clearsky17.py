# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Local contrast around an independent point proposal. Does not use camera ID or absolute position."""

import cv2
import numpy as np


def proposals(boxes, threshold=0.115, limit=24):
    return [b for b in boxes[:limit] if b[0] >= threshold]


mask = np.ones((32, 32), bool)
mask[9:23, 9:23] = False


def measure(im, boxes):
    if not boxes:
        return []
    y = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
    output = []
    for _, x, t, w, h in boxes:
        size = max(w, h)
        k = min(122, max(30, round(size * 4.0)))
        patch = cv2.getRectSubPix(y, (k, k), (float(x), float(t)))
        z = cv2.resize(patch, (32, 32), interpolation=cv2.INTER_AREA).astype("f")
        u = z[mask]
        mid = float(u.mean())
        spread = float(u.std())
        e = cv2.Laplacian(z, cv2.CV_32F)
        rough = float(np.abs(e[mask]).mean())
        core = z[11:21, 11:21]
        energy = float(np.abs(e[11:21, 11:21]).mean())
        peak = float(np.abs(core - mid).max())
        fall = abs(float(core.mean()) - mid)
        output.append([mid, spread, rough, energy, peak, fall])
    return output


def context(measures):
    mid, spread, rough, edge, peak, fall = measures
    return (
        min(1.0, max(0.0, (mid - 54.0) / 77.0)) ** 0.45
        * min(1.0, 17.0 / (spread + 0.1)) ** 0.55
        * min(1.0, 3.2 / (rough + 0.1)) ** 0.5
        * min(1.0, peak / (10.0 + 1.45 * spread)) ** 0.48
    )
