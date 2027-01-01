# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal patches from the current detection, with two previous background samples."""

from collections import deque

import cv2
import numpy as np

SIZE = 48


def readpatch(y, x0, y0, side):
    h, w = y.shape
    x = round(x0) - side // 2
    t = round(y0) - side // 2
    right = x + side
    bottom = t + side
    a = y[max(0, t) : min(h, bottom), max(0, x) : min(w, right)]
    if not a.size:
        raise ValueError("Box entirely outside image")
    if min(a.shape) < side:
        a = cv2.copyMakeBorder(
            a,
            max(0, -t),
            max(0, bottom - h),
            max(0, -x),
            max(0, right - w),
            cv2.BORDER_REPLICATE,
        )
    return cv2.resize(
        a,
        (SIZE, SIZE),
        interpolation=cv2.INTER_AREA if side > SIZE else cv2.INTER_CUBIC,
    )


def patch(y, prev, older, box):
    x, t, w, h = box[-4:]
    side = max(14, min(824, round(max(w, h) * 2.65)))
    a = readpatch(y, x, t, side)
    b = readpatch(prev, x, t, side) if prev is not y else a
    c = (
        readpatch(older, x, t, side)
        if older is not y and older is not prev
        else a
        if older is y
        else b
    )
    return np.stack((a, b, c))


class History:
    def __init__(self):
        self.items = deque(maxlen=4)

    def reset(self):
        self.items.clear()

    def read(self, im, boxes, still=False):
        if still:
            self.reset()
        y = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
        if self.items and self.items[-1].shape != y.shape:
            raise ValueError("Reset at a camera, resolution or shot change")
        last = self.items[-1] if self.items else y
        older = self.items[0] if self.items else y
        result = [patch(y, last, older, box) for box in boxes]
        if not still:
            self.items.append(y)
        return result
