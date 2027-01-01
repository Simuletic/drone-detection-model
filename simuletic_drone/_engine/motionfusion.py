# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal fusion of spatial detector votes with independent local-motion evidence.
Detector inputs only. Scores are ranks. Predictions never carry over from earlier times."""

import math
from collections import deque

import cv2
import numpy as np

from .appearance import Local, clip
from .policy import join
from .temporalnet import middle
from .union import agrees


def corroborated(b, observations):
    return max([c[0] for c in observations if agrees(b, c)] + [0.0])


def vehicle(b, objects):
    best = 0.0
    x, y, w, h = b[-4:]
    for label, s, u, v, a, d in objects:
        if s < 0.29 or label in (5, 16):
            continue
        if abs(u - x) < 0.53 * a and abs(v - y) < 0.54 * d and (a * d > 0.38 * w * h):
            best = max(best, s * clip(min(a / w, d / h) / 0.8))
    return best


def nearby(b, c):
    return max(b[3], c[3]) <= 3.1 * min(b[3], c[3]) + 1


def support(b, hist, scale):
    if not hist:
        return (0.0, 0.0, 0.0)
    s, x, y, w, h = b
    near = continuity = still = 0.0
    limit = min(185.0, max(46.0, max(w, h) * scale * 4.8))
    for p in hist[-1]:
        if not nearby(p, b):
            continue
        vx = x - p[1]
        vy = y - p[2]
        step = math.hypot(vx, vy) * scale
        if step > limit:
            continue
        if step < max(1.7, w * 0.075 * scale):
            still = max(still, p[0])
        move = clip((step - 0.7) / max(1.9, w * 0.12 * scale))
        near = max(near, p[0] * move * clip(1.3 - step / limit * 0.56))
        if len(hist) < 2 or move == 0.0:
            continue
        for r in hist[-2]:
            if not nearby(p, r):
                continue
            error = math.hypot(p[1] - r[1] - vx, p[2] - r[2] - vy) * scale
            agree = clip(1.55 - error / max(4.5, step * 0.55 + w * scale * 0.28))
            continuity = max(continuity, min(p[0], r[0]) * move * agree)
    return (near, continuity, still)


def local_motion(b, layers):
    if len(layers) < 2:
        return [0.0] * 7
    now = layers[-1]
    H, W = now.shape
    x, y, w, h = b[1:]
    margin = max(13, round(max(w, h) * 1.38))
    left = max(0, round(x) - margin)
    right = min(W, round(x) + margin + 1)
    top = max(0, round(y) - margin)
    bot = min(H, round(y) + margin + 1)
    if right - left < 9 or bot - top < 9:
        return [0.0] * 7
    sl = np.s_[top:bot, left:right]
    cur = now[sl]
    old = middle(
        layers[-2][sl],
        layers[-min(5, len(layers))][sl],
        layers[-min(11, len(layers))][sl],
    )
    u = cv2.GaussianBlur(cur, (3, 3), 0.65)
    v = cv2.GaussianBlur(old, (3, 3), 0.65)
    drift = cv2.absdiff(u, v)
    clear = cv2.max(
        cv2.subtract(u, cv2.dilate(v, None)), cv2.subtract(cv2.erode(v, None), u)
    )
    dif = cv2.addWeighted(drift, 0.32, clear, 0.68, 0)
    h0, w0 = u.shape
    xl = max(0, int(x - 0.57 * w) - left)
    yt = max(0, int(y - 0.59 * h) - top)
    xr = min(w0, math.ceil(x + 0.57 * w) - left)
    yb = min(h0, math.ceil(y + 0.59 * h) - top)
    if xr - xl < 2 or yb - yt < 2:
        return [0.0] * 7
    roi = np.s_[yt:yb, xl:xr]
    mask = np.ones_like(u)
    mask[roi] = 0
    area = max(1, (xr - xl) * (yb - yt))
    inside = dif[roi]
    peak = cv2.minMaxLoc(inside)[1]
    excess = cv2.subtract(dif, 9.0)
    strong = cv2.sumElems(excess[roi])[0]
    focus = strong / max(1.0, cv2.sumElems(excess)[0])
    outer = cv2.mean(excess, mask=mask)[0]
    density = float(strong / area)
    hot = cv2.inRange(dif, 16, 255)
    centerhot = cv2.countNonZero(hot[roi]) / area
    background = cv2.mean(hot, mask=mask)[0] / 255.0
    novel = cv2.max(
        cv2.subtract(u, cv2.dilate(v, None)), cv2.subtract(cv2.erode(v, None), u)
    )
    emergence = cv2.mean(novel[roi])[0]
    return [peak, density, focus, outer, centerhot, background, emergence]


class Signals:
    def __init__(self):
        self.local = Local()
        self.local.history = deque(maxlen=13)
        self.recent = deque(maxlen=3)

    def update(self, im, normal, conservative, appearance, objects, temporal):
        self.local.update(im)
        if len(self.local.history) == 1:
            self.recent.clear()
        scale = 640.0 / im.shape[1]
        xs = []
        motion = [list(b) for b in temporal[:18] if b[0] >= 0.27 and min(b[3:]) >= 1.5]
        base = [list(b) for b in normal if b[0] >= 0.075]
        extra = [
            b
            for b in conservative
            if b[0] >= 0.33 and (not any((agrees(b, p) for p in base)))
        ]
        for b in base + extra + motion:
            src = int(any((b is c for c in motion)))
            current = corroborated(b, normal)
            strict = corroborated(b, conservative)
            hint = corroborated(b, appearance)
            vis = corroborated(b, motion)
            ground = vehicle(b, objects)
            prior, track, stationary = support(b, self.recent, scale)
            photo = self.local.measure(b)
            change = local_motion(b, self.local.history)
            xs.append(
                [
                    *b,
                    src,
                    current,
                    strict,
                    hint,
                    vis,
                    ground,
                    prior,
                    track,
                    stationary,
                    *photo,
                    *change,
                ]
            )
        self.recent.append(motion)
        return xs


def rank(X, spec):
    if not len(X):
        return np.array([], dtype="float64")
    (
        s,
        x,
        y,
        w,
        h,
        src,
        current,
        strict,
        hint,
        vis,
        ground,
        prior,
        track,
        stationary,
        sky,
        mean,
        texture,
        dark,
        bright,
        edge,
        fine,
        mid,
        fixed,
        change,
        lags,
        res,
        low,
        width,
        peak,
        density,
        focus,
        outer,
        centerhot,
        background,
        emergence,
    ) = X.T

    def sat(a):
        return np.clip(a, 0.0, 1.0)

    hard = sat((ground - 0.28) / 0.43)
    sky = sat((sky - 0.14) / 0.77)
    localized = sat((focus - 0.08) / 0.51) * sat((0.37 - background) / 0.31)
    action = sat((peak - 12.0) / 30) * sat((density - 0.45) / 4.3)
    activity = sat((vis - 0.26) / 0.46) * action
    active = localized * activity
    sharp = sat((edge - 31) / 47) * sat((fine - 6) / 8.5)
    supported = sat((prior - 0.22) / 0.46)
    sustained = sat((track - 0.18) / 0.5)
    distinct = sat((density - 1) / 5.7) * sat((emergence - 0.9) / 5.0)
    ok = sat((width - 1.6) / 2) * sat((53.0 - width) / 20)
    static = sat((fixed - 0.36) / 0.49) * sat(lags) * sat((18.0 - change) / 9.0)
    static = np.maximum(static, sat((6.0 - peak) / 4.0) * sat(lags))
    strong = sat((current - 0.72) / 0.18)
    calm = 1.0 - sat((background - 0.02) / 0.18)
    ratio = np.maximum(w / np.maximum(h, 1.0), h / np.maximum(w, 1.0))
    shape = sat((5.1 - ratio) / 1.9)
    fresh = (
        activity
        * sat((focus + 0.03) / 0.58)
        * calm
        * (0.52 + 0.48 * sat((peak - 15) / 37))
    )
    keep = sat(1.0 - hard * spec.get("ground", 0.96))
    motionqual = fresh * shape * ok * keep * (1.0 - static)
    sky_score = (
        sky
        * (0.52 + 0.48 * sharp)
        * motionqual
        * (0.48 + 0.18 * supported + 0.18 * sustained + 0.16 * sat(vis / 0.79))
    )
    sky_score *= 1.0 - 0.86 * sat((stationary - 0.45) / 0.43) * (1.0 - sustained)
    sky_score *= sat((fine - 3.0) / 5.0)
    dark_score = (
        motionqual
        * (0.4 + 0.6 * sustained)
        * (0.54 + 0.46 * sat((vis - 0.37) / 0.5))
        * (0.6 + 0.4 * distinct)
    )
    rgb_hint = sat(hint / 0.28 + current / 0.35)
    mixed = motionqual * (0.38 + 0.35 * rgb_hint + 0.27 * sustained)

    def calibrated(score, t):
        return (
            score * (1.0 - t) / np.maximum(1e-05, score * (1.0 - t) + (1.0 - score) * t)
        )

    score = calibrated(current, 0.510471)
    if spec.get("base") == "strict":
        score = strict
    if spec.get("base") == "adaptive":
        reward = sat(
            0.83 * sky
            + 0.85 * active
            + 0.55 * distinct * localized
            + 0.5 * sustained
            + 0.44 * strong
        )
        score = np.maximum(
            strict, calibrated(current, 0.510471) * (0.58 + 0.42 * reward)
        )
    if spec.get("base") == "blend":
        score = np.maximum(
            strict,
            calibrated(current, 0.510471)
            * (0.76 + 0.24 * sat(sky + active + sustained)),
        )
    if spec.get("base") == "none":
        score = score * 0.0
    score *= 1.0 - spec.get("stop", 0.0) * static * (1.0 - 0.85 * strong)
    score *= 1.0 - spec.get("veto", 0.0) * hard * (1.0 - 0.9 * strong)
    score *= 1.0 - spec.get("start", 0.0) * (lags == 0) * (1.0 - 0.73 * sky) * (
        1.0 - strong
    )
    if spec.get("bonus", 0):
        bonus = spec["bonus"] * mixed * sat((current - 0.05) / 0.21)
        score += bonus * (1.0 - score)
    final = score * (1.0 - src)
    for component, name in [(sky_score, "sky"), (dark_score, "dark"), (mixed, "mixed")]:
        if spec.get(name, 0):
            candidate = calibrated(sat(component), spec[name]) * src
            final = np.maximum(final, candidate)
    return np.round(sat(final), 7)


def select(X, spec):
    a = np.asarray(X, dtype=np.float64)
    if not len(a):
        return []
    scores = rank(a, spec)
    pools = [
        [
            [float(v), *r[1:5].tolist()]
            for v, r in zip(scores, a)
            if v > 1e-05 and r[5] == k
        ]
        for k in (0, 1)
    ]
    return join(pools)
