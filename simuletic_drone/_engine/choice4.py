# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Frozen gates for current-frame proposals. No absolute position or test masks."""

import numpy as np

from .fusion3 import merge


def sat(x):
    return np.clip(x, 0.0, 1.0)


def optics(x):
    (
        light,
        std,
        texture,
        border,
        contrast,
        span,
        isolation,
        dark,
        fine,
        count,
        former,
        ref,
        mean,
        similar,
        maxchange,
        change,
        travel,
        peak,
    ) = x.T
    structure = np.maximum(
        sat((texture - 3) / 10),
        np.maximum(
            sat((border - 4) / 8),
            np.maximum(sat((isolation - 0.019) / 0.128), sat((std - 8.0) / 29.0)),
        ),
    )
    smooth = (
        sat((18 - texture) / 13)
        * sat((21 - border) / 15)
        * sat((0.156 - isolation) / 0.108)
        * sat((32 - std) / 24)
    )
    silhouette = sat((contrast - 14.0) / 34) * sat((fine - 4.0) / 13)
    visible = silhouette * smooth
    moving = sat(0.49 * maxchange + 0.75 * change) * sat((peak - 9) / 20.0)
    fixed = np.maximum(ref * sat(0.28 + mean * 1.35), sat((mean - 0.25) / 0.57)) * sat(
        0.63 + count * 0.18
    )
    steady = fixed * (1.0 - sat((moving - 0.32) / 0.68) * 0.84)
    detailed = steady * sat(0.13 + structure * 1.24)
    still = sat((mean - 0.55) / 0.4) * sat((count - 1.6) / 1.9)
    early = (count == 0).astype(float)
    return (
        structure,
        smooth,
        silhouette,
        visible,
        moving,
        steady,
        detailed,
        still,
        early,
        peak,
    )


def mainmap(rows):
    if not len(rows):
        return np.empty((0, 11))
    d, s, risk, size = rows[:, 4:8].T
    structure, smooth, body, visible, moving, same, fixed, still, early, peak = optics(
        rows[:, 8:]
    )
    trust = sat((s - 0.49) / 0.29)
    history = sat((1.0 - early) * 1.5)
    aerial = smooth * sat((size - 1.9) / 2.5) * sat((rows[:, 12] - 8) / 21.0)
    alive = sat(0.68 * moving + 0.68 * sat((peak - 14.0) / 23.0)) * (1.0 - fixed)
    permit = np.maximum(
        alive,
        np.maximum(0.84 * early * visible, 0.96 * visible * sat((s - 0.16) / 0.37)),
    )
    permit *= 1.0 - 0.94 * sat((risk - 0.3) / 0.42)
    soft = np.maximum(s, d * (0.08 + 0.92 * permit))
    evidence = sat((same - 0.21) / 0.57) * sat((structure - 0.02) / 0.61)
    repeated = sat((fixed - 0.2) / 0.49) * sat(0.95 + history)
    deflect = (
        np.maximum(repeated, evidence) * (0.94 - 0.48 * trust) * (1.0 - 0.92 * visible)
    )
    stationary = sat((0.16 + 1.33 * still) * same) * sat((0.56 - s) / 0.37) * history
    shade = np.maximum(stationary * sat(0.35 + 0.85 * structure), deflect)
    stray = sat((risk - 0.39) / 0.27) * sat((0.9 - s) / 0.35)
    weak = visible * alive * (1.0 - stray)
    valid = sat((size - 1.6) / 1.8) * sat((87.0 - size) / 54.0)
    clear = sat((smooth - 0.08) / 0.6) * sat((rows[:, 12] - 7.0) / 21.0) * valid
    support = np.maximum(sat((s - 0.14) / 0.31), clear)
    active = (
        alive * sat((rows[:, 12] - 13.0) / 24.0) * valid * sat((0.54 - risk) / 0.25)
    )
    defend = (
        sat((structure - 0.31) / 0.57)
        * sat((same - 0.11) / 0.34)
        * (1.0 - 0.84 * clear)
    )
    return np.column_stack(
        [
            d,
            s,
            soft,
            shade,
            stationary,
            weak,
            stray,
            early * (1.0 - visible) * (1.0 - trust),
            support,
            active,
            defend,
        ]
    )


def main(z, p):
    if not len(z):
        return np.empty(0)
    d, s, soft, shade, stationary, weak, stray, early, support, active, defend = z.T
    if p.get("structure", 0) > 0:
        guard = sat(p["structure"] * (1.0 - support) * (1.0 - 0.76 * active))
        limited = np.minimum(soft, d * sat(0.28 + active + support))
        soft = limited * (1.0 - guard)
        shade = np.maximum(shade, defend * p["structure"])
    primary = np.maximum(s, soft * p["flex"])
    primary = np.maximum(primary, s * (1.0 + p["boost"] * weak))
    primary = np.maximum(primary, s * (1.0 + p.get("lift", 0) * active))
    primary *= 1.0 - np.maximum(
        np.maximum(sat(shade * p["anchor"]), stationary * p.get("damp", 0.7)),
        stray * p.get("vehicle", 0.8),
    )
    primary *= 1.0 - early * p["first"]
    return np.round(sat(primary), 6)


def smallmap(rows):
    if not len(rows):
        return np.empty((0, 11))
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
        fresh,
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
        quick,
    ) = rows[:, 4:30].T
    P, Q, R, S, net, anchor, risk, near, move, same = rows[:, 30:40].T
    structure, smooth, body, visible, moving, stable, fixed, still, early, mx = optics(
        rows[:, 40:]
    )
    shape = (
        sat((aspect - 0.42) / 0.53)
        * sat((4.9 - aspect) / 1.9)
        * sat((size - 1.26) / 2.1)
        * sat((58 - size) / 24.0)
    )
    isolated = (
        sat((0.18 - clutter) / 0.14) * sat((0.11 - frac) / 0.08) * sat((16.0 - ko) / 12)
    )
    place = sat((15.0 - e1) / 11) * sat((27.0 - std) / 19) * sat((18 - e0) / 12)
    sky = np.maximum(visible, place * sat((span - 14) / 27)) * shape * isolated
    bright = sat((base - 44) / 68)
    veh = sat((risk - 0.18) / 0.5)
    target = (
        sat((k - 2.0) / 11.0)
        * sat((peak - 14.0) / 24.0)
        * sat((e - eb * 0.85 + 3) / 12.0)
        * sat((fill - 0.04) / 0.21)
    )
    active = (
        target
        * sat((fresh - 1.8) / 10.0)
        * sat((peak2 - 12) / 32.0)
        * sat((16 - change) / 12.0)
    )
    known = np.maximum(sat((net - 0.033) / 0.34), sat((anchor - 0.08) / 0.21))
    track = sat((move - 0.1) / 0.52)
    trail = sat((near - 0.14) / 0.56)
    motion = active * sat(0.6 * trail + 0.6 * track) * (1.0 - sat(same * 1.1))
    crosstalk = sat(0.11 + 1.7 * frac + clutter * 0.86 + ko * 0.07) * sat(1.0 - known)
    veto = (
        veh * 12.0
        + fixed * 13.0
        + crosstalk * 3.0
        + 4.0 * (1.0 - isolated)
        + 2.0 * sat((s0 - 38) / 35.0) * (1.0 - known)
    )
    key = sky * bright * sat(0.51 * target + 0.56 * active + 0.55 * motion)
    recover = np.maximum(key, active * motion * isolated * shape * target)
    return np.column_stack(
        [P, Q, R, S, key, known, motion, track, veto, recover, anchor]
    )


def bonus(z, p):
    if not len(z) or p.get("mode", -1) < 0:
        return np.zeros(len(z))
    P, Q, R, S, key, known, motion, track, veto, recover, anchor = z.T
    q = p["mode"]
    if q == 0:
        raw = 0.48 * P + 0.19 * Q + 0.24 * R + 0.09 * S
    elif q == 1:
        raw = 0.68 * P + 0.32 * Q
    elif q == 2:
        raw = 0.25 * P + 0.1 * Q + 0.41 * R + 0.24 * S
    elif q == 3:
        raw = 0.6 * P + 0.4 * R
    elif q == 4:
        raw = P
    else:
        raise ValueError(q)
    score = (
        raw
        + p["sky"] * key
        + p["known"] * known
        + p["motion"] * motion
        + p["track"] * track
        - p["cut"]
        - p["penalty"] * veto
    )
    if p.get("guard", 0):
        score -= p["guard"] * (1.0 - np.maximum(known, recover))
    return np.round(1.0 / (1.0 + np.exp(-np.clip(score, -29, 29) * 0.65)), 6)


def joined(a, b, x, y):
    base = [[float(s), *map(float, r[:4])] for s, r in zip(x, a) if s >= 0.001]
    add = [[float(s), *map(float, r[:4])] for s, r in zip(y, b) if s >= 0.02]
    return merge(base, add)


def apply(a, b, spec):
    a = np.asarray(a, "float64")
    b = np.asarray(b, "float64")
    return joined(a, b, main(mainmap(a), spec), bonus(smallmap(b), spec))
