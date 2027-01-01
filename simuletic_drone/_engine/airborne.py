# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Scoring for a daytime trial. No geography, annotations, clock or camera identifiers."""

import numpy as np

from .policy import join


def raw_maps(X):
    if not len(X):
        return np.empty((0, 8))

    def sat(x):
        return np.clip(x, 0.0, 1.0)

    def cal(s, t):
        return s * (1 - t) / np.maximum(1e-05, s * (1 - t) + t * (1 - s))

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
    sky = sat((sky - 0.14) / 0.78)
    clear = sat((sky - 0.17) / 0.69) * sat((16.0 - texture) / 9.0)
    small = sat((50.0 - width) / 20.0)
    shape = sat(
        (5.5 - np.maximum(w / np.maximum(h, 1.0), h / np.maximum(w, 1.0))) / 2.0
    )
    distinct = sat((peak - 9.0) / 27) * sat((density - 0.25) / 3.2)
    quiet = sat((0.14 - background) / 0.12)
    isolated = sat((focus + 0.01) / 0.62) * quiet
    sharp = sat((edge - 17.0) / 47.0) * sat((fine - 3.0) / 8.0)
    tiny = sat((19.0 - width) / 10) * sat((width - 1.6) / 2.0)
    visible = sat((fine - 4.0) / 7.0) * sat((edge - 23) / 36)
    supported = sat((prior - 0.24) / 0.42)
    sustained = sat((track - 0.18) / 0.5)
    hard = sat((ground - 0.28) / 0.46)
    big = sat((current - 0.75) / 0.17)
    stable = sat((fixed - 0.37) / 0.48) * sat(lags) * sat((19.0 - change) / 9.0)
    static = np.maximum(stable, sat((6.0 - peak) / 4.0) * sat(lags))
    repeated = sat((stationary - 0.45) / 0.43) * (1.0 - sustained)
    activity = sat((vis - 0.26) / 0.46) * distinct
    hardgate = 0.97 * hard * (1.0 - 0.54 * big)
    early = 0.33 * (lags == 0) * (1.0 - sky) * (1.0 - big)
    fixedgate = 0.96 * static * (1.0 - 0.88 * big) * (1.0 - 0.74 * sky)
    gate = 1.0 - np.maximum(np.maximum(hardgate, fixedgate), early)
    original = cal(current, 0.510471)
    base = original * gate
    cue = sat(hint / 0.37 + current / 0.36)
    body = shape * small * quiet * (1.0 - hard) * (1.0 - static) * distinct
    lift = (
        body
        * sat(current / 0.2)
        * (0.54 + 0.46 * sharp)
        * (0.49 * sky + 0.51 * isolated)
        * (0.52 + 0.28 * cue + 0.2 * sat(vis / 0.6))
    )
    open_bonus = (
        sky
        * visible
        * shape
        * sat(current / 0.24)
        * (0.55 + 0.45 * tiny)
        * (0.18 + 0.82 * distinct * quiet)
        * (1.0 - static)
        * (1.0 - hard)
    )
    sky_action = (
        body
        * sat((vis - 0.26) / 0.46)
        * sat((focus + 0.03) / 0.58)
        * (0.52 + 0.48 * sat((peak - 15) / 37))
    )
    airborne = (
        sky
        * (0.52 + 0.48 * sharp)
        * sky_action
        * (0.48 + 0.18 * supported + 0.18 * sustained + 0.16 * sat(vis / 0.79))
    )
    airborne *= (1.0 - 0.86 * repeated) * sat((fine - 3.0) / 5.0)
    isolated_movement = isolated * (0.34 + 0.66 * sat((emergence - 0.5) / 5.7))
    consistency = sat(0.1 + 0.58 * sustained + 0.32 * supported + 0.51 * cue)
    solid = sat((vis - 0.34) / 0.5)
    free = body * solid * isolated_movement * consistency * (1.0 - 0.89 * repeated)
    mixed = (
        body
        * solid
        * (0.42 + 0.58 * isolated)
        * (0.27 + 0.73 * cue)
        * (0.45 + 0.55 * consistency)
    )
    return np.column_stack(
        [src, base, lift, open_bonus, airborne, free, mixed, original]
    )


def combine(v, spec):
    if not len(v):
        return np.empty(0)
    source, base, lift, open_bonus, sky, motion, compound, raw = v.T
    score = base + (1.0 - base) * np.maximum(
        spec["lift"] * lift, spec["clear"] * open_bonus
    )
    direct = score * (1.0 - source)
    for component, name in [(sky, "sky"), (motion, "track"), (compound, "detail")]:
        if spec.get(name, 0):
            t = spec[name]
            detect = (
                component
                * (1.0 - t)
                / np.maximum(1e-06, component * (1.0 - t) + (1.0 - component) * t)
            )
            direct = np.maximum(direct, detect * source)
    return np.round(np.clip(direct, 0.0, 1.0), 7)


def select(X, spec):
    a = np.asarray(X, dtype=np.float64)
    if not len(a):
        return []
    scores = combine(raw_maps(a), spec)
    pools = [
        [
            [float(v), *r[1:5].tolist()]
            for v, r in zip(scores, a)
            if v > 1e-05 and r[5] == k
        ]
        for k in (0, 1)
    ]
    return join(pools)
