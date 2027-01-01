# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Per-shot sky support. Fix on the first frame of a stationary camera until a cut."""

import cv2
import numpy as np


def field(grid):
    a = grid[:, :, 0].astype("f") * (1 / 255.0)
    smooth = cv2.morphologyEx(
        a, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )
    return np.dstack(
        (
            smooth,
            cv2.blur(smooth, (5, 5)),
            cv2.dilate(smooth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))),
        )
    )


def scores(data, b, width, height):
    if not b:
        return np.empty(0, "f")
    a = np.asarray(b, "f")
    h, w, _ = data.shape
    x = np.clip(np.floor(a[:, 1] * (w / width)).astype(int), 0, w - 1)
    y = np.clip(np.floor(a[:, 2] * (h / height)).astype(int), 0, h - 1)
    p = data[y, x]
    return np.maximum.reduce((p[:, 0], p[:, 1] * 0.92, p[:, 2] * 0.61))
