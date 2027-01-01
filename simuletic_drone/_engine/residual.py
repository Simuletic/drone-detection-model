# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal appearance and background residual representation for fixed RGB cameras."""

from collections import deque

import cv2
import numpy as np


def representation(now, prev):
    cur = cv2.GaussianBlur(now, (3, 3), 0.56)
    old = cv2.GaussianBlur(prev, (3, 3), 0.56)
    signed = cv2.addWeighted(cur, 1.52, old, -1.52, 126)
    clear = cv2.max(
        cv2.subtract(cur, cv2.dilate(old, None)),
        cv2.subtract(cv2.erode(old, None), cur),
    )
    diff = cv2.absdiff(cur, old)
    value = cv2.addWeighted(clear, 1.94, diff, 0.9, 28)
    return cv2.merge([now, signed, value])


class History:
    def __init__(self):
        self.past = deque(maxlen=13)

    def update(self, gray):
        h = self.past
        if h and (
            h[-1].shape != gray.shape
            or cv2.absdiff(h[-1][::20, ::20], gray[::20, ::20]).mean() > 31
        ):
            h.clear()
        if not h:
            h.append(gray)
            return None
        a, b, c = (h[-1], h[-min(4, len(h))], h[-min(10, len(h))])
        ref = cv2.max(cv2.min(a, b), cv2.min(c, cv2.max(a, b)))
        h.append(gray)
        return ref


class Layer:
    def __init__(self, size):
        self.size = size
        self.history = History()

    def advance(self, im):
        s = self.size
        H, W = im.shape[:2]
        w, h = (round(W * s / max(W, H)), round(H * s / max(W, H)))
        l, t = ((s - w) // 2, (s - h) // 2)
        g = cv2.resize(
            cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (w, h), interpolation=cv2.INTER_LINEAR
        )
        ref = self.history.update(g)
        a = np.full((s, s, 3), 114, "uint8")
        if ref is not None:
            a[t : t + h, l : l + w] = representation(g, ref)
        return (a, (W, H, w, h, l, t, ref is not None))


def project(out, shape, sz):
    from .predict import dedup

    W, H, w, h, l, t, usable = shape
    if not usable:
        return []
    b = []
    for sc, x, y, u, v in out.tolist():
        X, Y = ((x * sz - l) * W / w, (y * sz - t) * H / h)
        if 0 <= X < W and 0 <= Y < H and (sc >= 0.0005):
            b.append([sc, X, Y, u * sz * W / w, v * sz * H / h])
    return np.round(dedup(b), 6).tolist()
