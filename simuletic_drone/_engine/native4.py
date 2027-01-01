# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal appearance change at camera resolution. No per-site calibration or camera coordinates."""

import math
from collections import deque

import cv2
import numpy as np

from .temporalnet import middle

SIDE = 32


def project_gray(im, cap=1600):
    a = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    H, W = a.shape
    w = min(cap, W)
    h = round(w * H / W)
    if w < W:
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
    return (a, W / w, H / h)


def deviation(a, b, d=3):
    kernel = np.ones((d, d), "uint8")
    return cv2.max(
        cv2.subtract(cv2.erode(b, kernel), a), cv2.subtract(a, cv2.dilate(b, kernel))
    )


def components(a, mask, cap):
    h, w = a.shape
    bridge = cv2.dilate(
        cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), "uint8")), None
    )
    n, z, stats, centers = cv2.connectedComponentsWithStats(bridge, 8)
    if n < 2:
        return []
    x, y, u, v, s = stats[1:].T
    u = np.maximum(u - 2, 1)
    v = np.maximum(v - 2, 1)
    maxwidth = min(175, w * 0.118)
    ok = (
        (s >= 14)
        & (u >= 2)
        & (v >= 2)
        & (u >= 0.28 * v)
        & (u <= 6 * v)
        & (u <= maxwidth)
        & (v <= maxwidth * 0.84)
    )
    ix = np.flatnonzero(ok)
    if len(ix) > cap * 5:
        sz = np.minimum(s[ix], 740) * np.minimum(1.0, s[ix] / (u[ix] * v[ix]) * 1.6)
        ix = ix[np.argsort(-sz, kind="stable")[: cap * 5]]
    out = []
    for j in ix.tolist():
        l = int(x[j])
        t = int(y[j])
        r = l + int(u[j]) + 2
        b = t + int(v[j]) + 2
        mat = a[t:b, l:r]
        peak = cv2.minMaxLoc(mat)[1]
        if peak < 21:
            continue
        area = cv2.countNonZero(mask[t:b, l:r])
        if area < 3:
            continue
        rank = (
            min(148, peak)
            * min(area, 38) ** 0.34
            * min(1.0, area * 5 / ((r - l) * (b - t)))
        )
        out.append((rank, (l, t, r, b), peak, area))
    return sorted(out, reverse=True)[:cap]


def patch(cur, ref, last, diff, just, box, peak, area):
    h, w = cur.shape
    l, t, r, b = box
    bw = r - l
    bh = b - t
    cx = (r + l) // 2
    cy = (b + t) // 2
    unit = max(8, int(math.ceil(max(bw, bh) * 1.76)))
    L = max(0, cx - unit)
    R = min(w, cx + unit)
    T = max(0, cy - unit)
    B = min(h, cy + unit)
    if R - L < 7 or B - T < 7:
        return
    roi = np.s_[T:B, L:R]
    b0 = np.s_[t - T : b - T, l - L : r - L]
    now = cur[roi]
    bg = ref[roi]
    prev = last[roi]
    mag = diff[roi]
    fresh = just[roi]
    mask = np.ones_like(now)
    mask[max(0, t - T - 1) : b - T + 1, max(0, l - L - 1) : r - L + 1] = 0
    edge = cv2.subtract(cv2.dilate(now, None), cv2.erode(now, None))
    bg_edge = cv2.subtract(cv2.dilate(bg, None), cv2.erode(bg, None))
    high = cv2.inRange(mag, 16, 255)
    base, std = cv2.meanStdDev(now, mask=mask)
    base = float(base.item())
    std = std.item()
    e1 = cv2.mean(edge, mask=mask)[0]
    e0 = cv2.mean(bg_edge, mask=mask)[0]
    bx = now[b0]
    bgx = bg[b0]
    lo, hi, *_ = cv2.minMaxLoc(bx)
    m0, s0 = cv2.meanStdDev(bgx)
    m0 = m0.item()
    s0 = s0.item()
    e = cv2.mean(edge[b0])[0]
    eb = cv2.mean(bg_edge[b0])[0]
    k = cv2.mean(mag[b0])[0]
    ko = cv2.mean(mag, mask=mask)[0]
    new = cv2.mean(fresh[b0])[0]
    change = cv2.mean(fresh, mask=mask)[0]
    clutter = cv2.mean(high, mask=mask)[0] / 255.0
    span = max(0.0, max(hi - base, base - lo))
    meas = [
        base,
        std,
        e1,
        e0,
        lo,
        hi,
        span,
        m0,
        s0,
        e,
        eb,
        k,
        ko,
        new,
        change,
        clutter,
        peak,
        area / max(1, bw * bh),
        cv2.minMaxLoc(fresh[b0])[1],
    ]
    full = cv2.merge([now, bg, prev])
    if full.shape[:2] != (unit * 2, unit * 2):
        full = cv2.copyMakeBorder(
            full,
            T + unit - cy,
            cy + unit - B,
            L + unit - cx,
            cx + unit - R,
            cv2.BORDER_REPLICATE,
        )
    img = cv2.resize(
        full,
        (SIDE, SIDE),
        interpolation=cv2.INTER_AREA if full.shape[1] > SIDE else cv2.INTER_LINEAR,
    )
    return (meas, img)


class Native:
    def __init__(self, width=1600, limit=22):
        self.width = width
        self.limit = limit
        self.mem = deque(maxlen=13)

    def observe(self, frame):
        a, sx, sy = project_gray(frame, self.width)
        h, w = a.shape
        p = self.mem
        if p and (
            a.shape != p[-1].shape
            or cv2.mean(cv2.absdiff(a[::14, ::14], p[-1][::14, ::14]))[0] > 28
        ):
            p.clear()
        if not p:
            self.mem.append(a)
            return ([], [])
        old = p[-1]
        past = (
            middle(old, p[-min(4, len(p))], p[-min(10, len(p))])
            if len(p) >= 4
            else p[0]
        )
        dif = deviation(a, past)
        if old is past:
            recent = dif
        else:
            recent = deviation(a, old)
        x = 1.0 * cv2.mean(dif[::4, ::4])[0]
        y = 1.0 * cv2.mean(recent[::4, ::4])[0]
        fresh = 1 if len(p) < 4 else 0
        p.append(a)
        if x > 17.0 or y > 17.0:
            return ([], [])
        cutoff = int(min(36, max(15, 14 + 2.25 * x)))
        binary = cv2.inRange(dif, cutoff, 255)
        frac = cv2.mean(binary)[0] / 255.0
        found = components(dif, binary, self.limit)
        f = []
        xs = []
        for _, box, peak, area in found:
            res = patch(a, past, old, dif, recent, box, peak, area)
            if not res:
                continue
            meas, image = res
            l, t, r, b = box
            bw = r - l
            bh = b - t
            cx = (l + r) * 0.5
            cy = (t + b) * 0.5
            f.append(
                [
                    cx * sx,
                    cy * sy,
                    bw * sx,
                    bh * sy,
                    *meas,
                    x,
                    y,
                    frac,
                    max(bw, bh) * 640.0 / w,
                    bw / bh,
                    math.log1p(area),
                    fresh,
                ]
            )
            xs.append(image)
        return (f, xs)


def features(rows):

    def z(x, scale):
        return np.clip(x / scale, 0.0, 4.0)

    if not len(rows):
        return np.zeros((0, 33), "float32")
    (
        base,
        std,
        e1,
        e0,
        lo,
        hi,
        span,
        m0,
        s0,
        e,
        eb,
        k,
        ko,
        new,
        change,
        clutter,
        peak,
        fill,
        peak2,
        x,
        y,
        frac,
        size,
        aspect,
        count,
        fresh,
    ) = rows[:, 4:].T
    balanced = [
        base / 255.0,
        z(std, 32),
        z(e1, 16),
        z(e0, 16),
        lo / 255.0,
        hi / 255.0,
        z(span, 95),
        m0 / 255.0,
        z(s0, 35),
        z(e, 30),
        z(eb, 30),
        z(k, 40),
        z(ko, 5),
        z(new, 40),
        z(change, 5),
        z(clutter, 0.06),
        z(peak, 110),
        fill,
        z(peak2, 110),
        z(x, 3),
        z(y, 3),
        z(frac, 0.02),
        np.log(np.maximum(1, size)) / 3.0,
        np.log(aspect),
        count / 5.0,
        fresh,
        z(k / (ko + 0.46), 23),
        z(new / (change + 0.46), 23),
        z(peak / (span + 6), 1),
        z(span / (std + 7), 6),
        z(abs(m0 - base), 32),
        z((e + 3) / (eb + 3), 3),
        z((new + 0.8) / (k + 0.8), 1.0),
    ]
    return np.stack(balanced, axis=-1).astype("float32")


__all__ = ["middle"]
