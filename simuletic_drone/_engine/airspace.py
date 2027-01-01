# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""An extra spatial vote for isolated sky silhouettes in frames containing several flight candidates."""

import numpy as np

from .fusion3 import calibrate, cues, sat


def clusters(a, logits, frames):
    if not len(a):
        return np.empty((0, 2))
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
    detail = a[:, 25]
    color = np.maximum(a[:, 20], a[:, 21])
    voters = (b > 0.021).astype(float) + (c > 0.021) + (p > 0.021)
    nominal = np.maximum(b, np.maximum(c, p))
    det = sat((nominal - 0.018) / 0.085)
    movement = sat((np.maximum(r, s) - 0.13) / 0.54)
    supported = sat(
        voters * 0.24 + det * 0.51 + 0.33 * movement + 0.3 * sat((t - 0.05) / 0.45)
    )
    visible = (
        sat((detail - 1.6) / 8.6)
        * sat((color - 9.0) / 24.0)
        * sat((a[:, 24] - 13.0) / 24.0)
    )
    airborne = (
        iso
        * visible
        * sat((1.85 - np.abs(a[:, 35])) / 0.57)
        * sat((a[:, 34] - 1.25) / 1.8)
        * sat((59 - a[:, 34]) / 29)
    )
    modifier = sat((logits + 6.6) / 5.8)
    veto = (1.0 - sat((g - 0.25) / 0.31)) * (1.0 - fixed)
    vote = airborne * veto * sat(nominal / 0.08) * supported
    rep = (
        vote
        * (0.64 + 0.36 * modifier)
        * (0.35 + 0.65 * np.maximum(active, sat((f - 0.25) / 0.5)))
    )
    count = np.bincount(frames, weights=(rep > 0.43).astype(float))[frames] - (
        rep > 0.43
    )
    density = sat((count - 0.15) / 1.85)
    launch = sat((a[:, 36] - 7.0) / 15.0) * sat((a[:, 37] - 0.12) / 0.74)
    confirm = np.maximum(sat((nominal - 0.18) / 0.28), np.maximum(launch, early * 0.69))
    anchors = np.flatnonzero(rep > 0.43)
    reach = np.zeros(len(a), dtype="float64")
    if len(anchors):
        lo = np.searchsorted(frames, frames[anchors], side="left")
        hi = np.searchsorted(frames, frames[anchors], side="right")
        widths = 640.0 * np.max(a[:, 2:4], axis=1) / np.maximum(0.01, a[:, 34])
        for j, l, h in zip(anchors, lo, hi):
            if h <= l + 1:
                continue
            where = np.s_[l:h]
            tone = sat((56.0 - np.abs(a[where, 14] - a[j, 14])) / 27.0) * sat(
                (48.0 - np.abs(a[where, 18] - a[j, 18])) / 23.0
            )
            prox = sat((0.36 - np.abs(a[where, 1] - a[j, 1]) / widths[j]) / 0.135)
            reach[where] += tone * prox
        reach[anchors] -= 1.0
    confirm = np.maximum(confirm, sat((reach - 0.34) / 1.46))
    collective = (
        vote
        * density
        * (0.63 + 0.37 * modifier)
        * (0.74 + 0.26 * active)
        * (0.08 + 0.92 * confirm)
    )
    solo = (
        airborne
        * dynamic
        * local
        * veto
        * sat(
            0.28 * (voters > 0)
            + 0.34 * movement
            + 0.28 * det
            + 0.28 * sat((f - 0.16) / 0.39)
        )
    )
    solo *= 0.54 + 0.46 * modifier
    return np.column_stack((collective, solo))


def boost(extra, x, spec):
    if not len(extra):
        return extra
    c = spec.get("crowd", 1.0)
    s = spec.get("solo", 1.0)
    return np.round(
        np.maximum(np.maximum(extra, calibrate(x[:, 0], c)), calibrate(x[:, 1], s)), 6
    )
