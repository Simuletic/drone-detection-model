# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal fusion. Both inference paths require a current-frame observation."""

import numpy as np

from .proposal3 import History
from .union import agrees
from .weight3 import attach, scores


def sat(x):
    return np.clip(x, 0.0, 1.0)


def cues(X):
    (
        sky,
        mean,
        std,
        texture,
        contact,
        blue,
        green,
        dark,
        bright,
        delta,
        rich,
        sharp,
        fine,
        inside,
        outside,
        border,
        static,
        close,
        corr,
        still,
        lags,
        width,
        aspect,
        peak,
        density,
        focus,
        outer,
        centerhot,
        background,
        emergence,
    ) = X.T
    smooth = (
        sat((13.0 - texture) / 8.5)
        * sat((17.0 - contact) / 10.0)
        * sat((23.0 - std) / 18.0)
    )
    clean = sat((0.14 - outside) / 0.11) * sat((0.195 - border) / 0.15)
    silhouette = (
        sat((np.maximum(dark, bright) - 12.0) / 29.0)
        * sat((sharp - 15) / 29)
        * sat((fine - 2.7) / 10.0)
        * sat(inside / 0.052)
        * sat((0.84 - inside) / 0.31)
    )
    isolated = sat((sky - 0.14) / 0.76) * smooth * clean
    center = isolated * silhouette
    local = sat((0.12 - background) / 0.108) * sat((focus + 0.01) / 0.62)
    dynamic = sat((peak - 9) / 33.0) * sat((density - 0.25) / 3.6) * local
    active = (
        sat((peak - 6) / 26.0)
        * sat((density - 0.08) / 1.94)
        * sat((0.17 - background) / 0.138)
    )
    matched = np.maximum(
        0.9 * sat((still - 0.32) / 0.44),
        np.maximum(sat((static - 0.29) / 0.58), 0.68 * sat((close - 0.35) / 0.48)),
    )
    stable = np.maximum(matched, (lags > 0) * sat((9.0 - peak) / 5.0))
    structure = np.maximum(
        sat((texture - 4.1) / 9),
        np.maximum(sat((contact - 5.0) / 12), sat((border - 0.026) / 0.15)),
    )
    stationary = stable * sat((structure - 0.02) / 0.65) * (1.0 - 0.91 * center)
    noise = sat((background - 0.02) / 0.12)
    startup = (lags == 0).astype(float)
    return (
        center,
        isolated,
        silhouette,
        local,
        dynamic,
        active,
        stable,
        stationary,
        structure,
        noise,
        startup,
    )


def extra_map(a, rank):
    b, c, p, r, s, g, f, t, i = a[:, 4:13].T
    (
        center,
        iso,
        shape,
        local,
        dynamic,
        active,
        stable,
        fixed,
        structure,
        noise,
        early,
    ) = cues(a[:, 13:])
    mix = np.maximum(b, np.maximum(c, p))
    vote = sat((b + c + p - 0.018) / 0.24)
    seen = sat((f - 0.25) / 0.39)
    track = sat((t - 0.18) / 0.5)
    wall = sat((g - 0.26) / 0.37)
    trust = sat((mix - 0.48) / 0.37)
    engaged = sat((np.maximum(r, s) - 0.14) / 0.47)
    weak = sat((mix - 0.018) / 0.1)
    corroborate = sat(
        vote * 0.57 + weak * 0.26 + engaged * 0.5 + track * 0.36 + seen * 0.23
    )
    peak, detail, focus, outer, centerhot, background, emergence = a[:, 36:].T
    width = a[:, 34]
    aspect = a[:, 35]
    ratio = sat((1.91 - np.abs(aspect)) / 0.56)
    minsize = sat((width - 1.42) / 1.38)
    tangible = sat((a[:, 24] - 12.0) / 30.0) * sat((a[:, 25] - 1.0) / 8.0)
    hard = (1.0 - 0.94 * wall) * (1.0 - fixed) * (1.0 - noise * 0.85)
    signals = ratio * minsize * hard * sat((76 - width) / 30.0) * tangible
    airy = (
        center
        * signals
        * (0.56 + 0.44 * corroborate)
        * (0.58 + 0.42 * np.maximum(np.maximum(weak, dynamic), engaged))
    )
    free = (
        dynamic
        * signals
        * (0.47 + 0.53 * sat((emergence - 0.4) / 5.1))
        * (0.21 + 0.42 * engaged + 0.37 * corroborate)
    )
    free *= (
        0.48
        + 0.38 * sat(0.28 * vote + 0.47 * track + 0.6 * weak + 0.29 * seen)
        + 0.14 * iso
    )
    wide = iso * active * tangible * signals * (0.47 + 0.53 * corroborate)
    danger = (
        8.0 * wall * (1.0 - 0.7 * trust)
        + 8 * fixed
        + 2.0 * noise
        + 2.6 * early * (1.0 - center) * (1.0 - trust)
    )
    weakspot = 2.1 * (1.0 - active) * (1.0 - center) * (1.0 - trust) + 1.3 * (
        1.0 - local
    ) * (1.0 - vote)
    loose = (0.33 + 0.67 * corroborate) * (0.66 + 0.34 * sat((rank + 4.0) / 4.5))
    motion = sat((peak - 8.0) / 19.0) * sat((detail - 0.15) / 1.15)
    validate = np.maximum(sat((mix - 0.32) / 0.32), sat(0.3 * engaged + 0.95 * motion))
    static = stable * (1.0 - sat((mix - 0.51) / 0.28)) * (1.0 - 0.7 * motion)
    discount = (0.13 + 0.87 * validate) * (1.0 - 0.91 * static)
    airy *= discount
    wide *= discount
    danger += (
        6.0 * static + 1.6 * structure * (1.0 - vote) + 1.2 * early * (1.0 - trust)
    )
    return np.column_stack(
        [
            rank - danger - weakspot,
            airy * loose,
            free * loose,
            wide * loose,
            wall,
            fixed,
            shape,
            active,
            center,
            iso,
            trust,
            tangible,
        ]
    )


def main_map(a):
    (
        focus,
        iso,
        shape,
        local,
        dynamic,
        active,
        stable,
        fixed,
        structure,
        noise,
        start,
    ) = cues(a[:, 5:])
    clear = sat((iso - 0.1) / 0.58)
    risk = start * (1.0 - clear) * (1.0 - sat((a[:, 0] - 0.74) / 0.19))
    nochange = (1.0 - start) * (1.0 - active) * sat((structure - 0.05) / 0.55) * stable
    stop = np.maximum(fixed, nochange * (1.0 - focus))
    return np.column_stack([a[:, 0], stop, risk])


def calibrate(v, t):
    if t >= 1:
        return np.zeros_like(v)
    return v * (1.0 - t) / np.maximum(1e-05, v * (1.0 - t) + (1.0 - v) * t)


def extra_scores(parts, p):
    if not len(parts):
        return np.empty(0)
    rank, air, motion, wide, car, fixed, shape, active, center, iso, trust, tangible = (
        parts.T
    )
    score = np.zeros(len(rank))
    method = p.get("rule", "both")
    if method in ("both", "mlp"):
        z = rank - p["cut"] + p["sky"] * air + p["move"] * motion + p["width"] * wide
        score = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
    if method in ("both", "analytic"):
        conf = sat((rank + p.get("offset", 4.0)) / p.get("spread", 5.0))
        score = np.maximum(score, calibrate(air * (0.49 + 0.51 * conf), p["air"]))
        score = np.maximum(score, calibrate(motion * (0.39 + 0.61 * conf), p["free"]))
        score = np.maximum(score, calibrate(wide * (0.33 + 0.67 * conf), p["wide"]))
    return np.round(sat(score), 6)


def main_scores(parts, p):
    if not len(parts):
        return np.empty(0)
    s, fixed, risk = parts.T
    adjust = np.maximum(
        sat(fixed * p.get("still", 1.0)), sat(risk * p.get("startup", 0.68))
    )
    return np.round(s * (1.0 - adjust), 6)


def similar(x, y):
    return agrees(x, y) or (
        abs(x[1] - y[1]) < max(x[3], y[3]) * 0.34
        and abs(x[2] - y[2]) < max(x[4], y[4]) * 0.38
    )


def merge(primary, aux):
    z = []
    for b in sorted(primary + aux, reverse=True):
        if any((similar(b, x) for x in z)):
            continue
        z.append(b)
        if len(z) >= 32:
            break
    return z


def combine(v, b, ranks, p):
    extra = []
    base = []
    if v:
        a = np.asarray(v, dtype="float64")
        m = extra_scores(extra_map(a, ranks), p)
        if p.get("crowd", 1) < 1 or p.get("solo", 1) < 1:
            from .airspace import boost, clusters

            m = boost(m, clusters(a, ranks, np.zeros(len(a), int)), p)
        extra = [[float(s), *x[:4]] for x, s in zip(v, m) if s >= 0.0001]
    if b:
        g = np.asarray(b, dtype="float64")
        m = main_scores(main_map(g), p)
        base = [[float(s), *x[1:5]] for x, s in zip(b, m) if s >= 0.0001]
    return merge(base, extra)


class Fusion:
    def __init__(self, profiles, weights):
        self.profiles = profiles
        self.weights = {k: attach([v])[0] for k, v in weights.items()}
        self.reset()

    def reset(self):
        self.history = {p["high"]: History(p["high"]) for p in self.profiles.values()}

    def advance(self, im, obs, baseline):
        out = {}
        for high, history in self.history.items():
            v, b = history.feed(im, obs, baseline)
            predictions = {}
            for k, p in self.profiles.items():
                if p["high"] != high:
                    continue
                for name in p["weights"]:
                    if name not in predictions:
                        predictions[name] = scores(v, [self.weights[name]])
                rank = sum((predictions[name] for name in p["weights"])) / len(
                    p["weights"]
                )
                out[k] = combine(v, b, rank, p)
        return out
