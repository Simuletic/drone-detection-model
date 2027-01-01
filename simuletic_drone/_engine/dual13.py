# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal recovery for occluded, bright and fast drones using cross-model support.
Input rectangles are always native image centre x, y, width, height. An object needs no motion to qualify.
"""

import numpy as np

from .pass12 import boxes, context, rank, u


def scores(x, ix, days):
    """Match previous detector proposals to current ones, without consulting labels."""
    out = np.zeros((len(x), 2))
    assert len(ix) == len(days) + 1 and ix[-1] == len(x)
    for a, b, raw in zip(ix[:-1], ix[1:], days, strict=True):
        if b == a or not len(raw):
            continue
        t = np.asarray(raw, float)
        t = t[t[:, 0] >= 0.025]
        if not t.size:
            continue
        z = x[a:b, None, :4]
        dx = np.abs(z[:, :, :2] - t[None, :, 1:3])
        s = np.maximum(z[:, :, 2:], t[None, :, 3:5])
        r = np.minimum(z[:, :, 2:], t[None, :, 3:5])
        offset = (dx / (2.0 + s * 0.52)).max(2)
        coverage = ((r + 2) / (s + 2)).min(2)
        tight = u(1.13 - 1.6 * offset) * u(coverage * 1.72)
        partial = u(1.45 - 1.06 * offset) * u(coverage * 2.7)
        out[a:b, 0] = (tight * t[:, 0]).max(1)
        out[a:b, 1] = (partial * t[:, 0]).max(1)
    return out


def features(m, ix, days, cfg):
    day, loose = scores(m, ix, days).T
    y = context(m, cfg["camera"])
    (
        o,
        v,
        primary,
        extended,
        displaced,
        full,
        footprint,
        alone,
        recurrent,
        still,
        leaf,
        sky_body,
        structure,
        weak,
        fixed,
        haze,
        green_shape,
        stick,
        trusted,
        rescue,
        visible,
        dark_object,
        open_view,
        clearance,
        danger,
        waterroad,
        bright,
        speck,
        texture,
        slope,
        urban,
        near_dark,
    ) = y.T
    a = rank(y, cfg["final"]["lookout"])
    b = rank(y, cfg["final"]["farview"])
    fine = np.maximum(v, o)
    attach = u(0.68 * structure + 0.56 * stick + 0.55 * green_shape + 0.23 * leaf)
    fixed_scene = u(
        0.68 * fixed + 0.64 * attach + 0.27 * slope + 0.29 * texture + 0.23 * urban
    ) * u(0.65 * still + 0.61 * recurrent + 0.36 * leaf + 0.36 * (1.0 - displaced))
    pale = u(0.6 * weak + 0.7 * speck + 0.51 * bright + 0.54 * haze)
    isolated = u(
        (0.68 * near_dark + 0.64 * full + 0.32 * trusted + 0.66 * visible)
        * u(0.83 * dark_object + 0.79 * sky_body + 0.46 * alone)
    )
    assert np.all(fine < 1.005)
    independent = u(0.73 * day + 0.32 * loose)
    mobile = u(
        (0.82 * displaced + 0.39 * footprint + 0.42 * full)
        * u(1.12 - 0.69 * recurrent - 0.29 * still)
    )
    detail = u(
        (0.74 * footprint + 0.57 * displaced + 0.68 * full + 0.55 * near_dark)
        * u(1.12 - 0.56 * weak - 0.45 * leaf)
    )
    release = u(0.66 * mobile + 0.31 * isolated + 0.23 * visible + 0.26 * displaced)
    prove = u(0.73 * independent + 0.46 * u((fine - 0.36) * 2.1) + 0.46 * mobile)
    clutter = u(
        0.33 * attach + 0.51 * texture + 0.32 * urban + 0.43 * pale + 0.48 * fixed_scene
    )
    rig = u(
        0.71 * fixed_scene
        + 0.62 * attach
        + 0.49 * fixed
        + 0.32 * green_shape
        + 0.32 * stick
        + 0.21 * leaf
    )
    glare = u(0.78 * pale + 0.45 * speck + 0.39 * weak + 0.19 * bright) * u(
        1.11 - 0.61 * mobile - 0.38 * isolated
    )
    body = u(0.66 * isolated + 0.57 * release + 0.26 * independent + 0.38 * sky_body)
    intact = u(
        0.51 * sky_body
        + 0.68 * dark_object
        + 0.4 * alone
        + 0.56 * open_view
        + 0.24 * near_dark
    )
    still_penalty = (
        u(0.73 * recurrent + 0.72 * still)
        * u(
            0.75 * rig + 0.39 * glare + 0.26 * slope + 0.21 * texture + 0.14 * waterroad
        )
        * u(1.02 - 0.84 * isolated)
    )
    safe = u(
        0.44 * independent
        + 0.36 * isolated
        + 0.42 * mobile
        + 0.54 * displaced
        + 0.22 * detail
        + 0.48 * intact
    )
    return np.column_stack(
        [
            a,
            b,
            fine,
            day,
            loose,
            independent,
            displaced,
            footprint,
            still,
            glare,
            attach,
            rig,
            clutter,
            isolated,
            mobile,
            detail,
            release,
            prove,
            body,
            intact,
            still_penalty,
            waterroad,
            open_view,
            recurrent,
            safe,
            full,
            near_dark,
            visible,
            green_shape,
            texture,
        ]
    )


def signal(z, p):
    (
        a,
        b,
        fine,
        day,
        loose,
        independent,
        displaced,
        footprint,
        still,
        glare,
        attach,
        rig,
        clutter,
        isolated,
        mobile,
        detail,
        release,
        prove,
        body,
        intact,
        still_penalty,
        waterroad,
        open_view,
        recurrent,
        safe,
        full,
        near_dark,
        visible,
        green_shape,
        texture,
    ) = z.T
    brake = u(
        1.0
        - p["relax"]
        * u(0.79 * isolated + 0.6 * intact + 0.41 * displaced + 0.42 * independent)
    )
    weak = np.maximum.reduce(
        [
            p["stationary"] * still_penalty,
            p["glint"] * glare,
            p["tree"] * rig,
            p["low"] * waterroad,
        ]
    )
    first = np.maximum(a, b * p["reach"]) * u(1.0 - brake * weak)
    scene = u(
        1.0
        - p["free"]
        * u(0.82 * mobile + 0.51 * independent + 0.42 * displaced + 0.43 * isolated)
    )
    noise = np.maximum.reduce(
        [
            p["parked"] * still_penalty,
            p["surface"] * waterroad,
            p["bush"] * rig,
            p["dim"] * glare,
            p["cities"] * clutter,
        ]
    )
    permit = u(
        p["confirm"] * independent
        + p["speed"] * mobile * detail
        + p["air"] * intact * body
        + p["other"] * detail
        + p["trusted"] * u((fine - 0.61) * 3.0) * prove
    )
    evidence = np.maximum.reduce([fine, loose * p["third"], independent * p["tight"]])
    recover = (
        evidence
        * permit
        * u(1.0 - noise * scene)
        * u(
            1.0
            - p["floor"]
            * still_penalty
            * u(1.08 - 0.74 * displaced - 0.54 * independent)
        )
    )
    t = p["cut"]
    expanded = recover * (1.0 - t) / np.maximum(1e-08, t + (1.0 - 2.0 * t) * recover)
    return np.round(np.maximum(first, expanded), 6)


def classify(x, day, cfg, profiles):
    if not len(x):
        return {k: [] for k in profiles}
    z = features(x, [0, len(x)], [day], cfg)
    return {k: boxes(x, signal(z, p)) for k, p in profiles.items()}
