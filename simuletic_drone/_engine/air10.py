# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Recall-first scoring. Rescue small dark targets, discount landmarks and extremely bright glints."""

import numpy as np

from .fusion3 import merge


def u(x):
    return np.clip(x, 0.0, 1.0)


def ingredients(X):
    (
        x,
        y,
        w,
        h,
        opening,
        detail,
        sky,
        water,
        street,
        building,
        trees,
        animal,
        soft,
        rim,
        surround,
        near,
        fraction,
        age,
        level,
        spread,
        sd,
        dark,
        light,
        area,
        border,
        remote,
        power,
        a,
        b,
        c,
        d,
        e,
        f,
        g,
        j,
        k,
    ) = X.T
    skyview = u(1.43 * np.maximum(sky, 0.68 * soft + 0.32 * surround))
    off = u(1.0 - skyview)
    hard = u(np.maximum(np.maximum(street, water), building))
    brush = u(0.84 * trees + 0.49 * hard)
    thin = u((0.21 - area) / 0.17)
    cover = u((area - 0.04) / 0.28)
    low = u((23.0 - dark) / 18.0)
    pigment = u((dark - light + 8) / 23.0) * u((dark - 5) / 10.0)
    shine = u((light - dark + 4.0) / 19.0) * u((light - 3.0) / 12.0)
    variance = u((0.55 * sd + 0.45 * spread - 4.0) / 17.0)
    ring = u(np.maximum(8.0 * border, 5.0 * remote))
    attachment = u(0.58 * variance + 0.87 * ring)
    flat = u(1.0 - attachment)
    lock = np.maximum.reduce(
        [0.82 * u(a * 2.15), u(c * 2.2), u((b - 0.14) * 1.32) * u(c * 3 + 0.32)]
    )
    fresh = np.maximum.reduce(
        [u(g * 1.9), u(k * 2.3), u((j - 0.18) * 1.6) * u(k * 4 + 0.29)]
    )
    now = np.maximum.reduce(
        [u(d * 1.86), u(f * 2.3), u((e - 0.14) * 1.19) * u(f * 4 + 0.19)]
    )
    moved = u(np.maximum.reduce([lock, now * 0.91, fresh * 0.93]))
    proven = u(0.63 * moved + 0.37 * u((c + f + k) * 1.02))
    rigid = u(1.17 - 0.52 * lock - 0.41 * fresh - 0.55 * now)
    alone = u(0.48 * skyview + 0.65 * flat + 0.3 * near) * u(
        1.12 - 0.72 * ring - 0.38 * hard
    )
    opaque = u((dark - 11.0) / 27.0) * u(1.06 - light / 90.0)
    sky_target = u((0.44 * opaque + 0.4 * pigment + 0.54 * proven) * alone) * u(
        1.26 - 0.73 * thin
    )
    likely_air = u(skyview * 0.83 + 0.42 * surround + 0.31 * soft) * u(
        1.16 - 0.91 * hard - 0.53 * trees
    )
    static = u((0.72 * attachment + 0.44 * brush + 0.32 * off + 0.27 * shine) * rigid)
    prior = u(0.32 * off + 0.72 * attachment + 0.33 * hard + 0.34 * shine) * u(
        1.0 - lock
    )
    late = u(age * 0.46)
    hot = u(
        (1.0 - 0.88 * proven)
        * (0.3 + 0.81 * attachment + 0.32 * thin + 0.48 * brush + 0.26 * shine)
    )
    tether = u(attachment * ring * u(0.14 + 1.0 - now * 0.94) * u(1.1 - 0.72 * proven))
    steady = np.maximum.reduce(
        [static * late, 0.94 * prior * late * hot, tether * 0.95]
    )
    stems = u(
        (0.25 + 0.8 * attachment)
        * (0.44 + 0.9 * ring)
        * (0.36 + 0.77 * variance + 0.54 * trees)
    ) * u(1.15 - 0.61 * proven - 0.42 * opaque)
    reflection = u(
        shine
        * u(0.33 + 0.44 * thin + 0.52 * low + 0.59 * water + 0.36 * off + 0.38 * brush)
        * u(1.03 - 0.32 * cover)
    )
    speck = u(
        u((23.0 - np.maximum(dark, light)) / 13.0)
        * u(1.18 - 0.68 * cover)
        * u(0.32 + 0.79 * thin + 0.56 * shine)
    )
    first = (
        u(1.0 - age)
        * u(0.5 * attachment + 0.45 * ring + 0.37 * brush + 0.4 * off)
        * u(1.14 - 0.73 * opaque - 0.17 * cover)
    )
    moving = u(proven * 1.3 + now * 0.34)
    road = u(np.maximum(street, water) * 1.58) * u(1.04 - 0.67 * likely_air)
    texture = u(u(0.38 + 1.25 * off) * u(1.16 - 0.91 * likely_air - 0.19 * animal))
    anchored = u(
        np.maximum(brush * 1.06, attachment * 0.9)
        * u(1.22 - 0.52 * proven - 0.33 * opaque - 0.44 * likely_air)
    )
    risky = u(np.maximum.reduce([anchored, steady, 0.91 * first]))
    preserve = u(0.62 * sky_target + 0.66 * likely_air * opaque + 0.57 * proven * alone)
    standby = u(1.04 - 0.93 * preserve) * u(
        0.15 + 0.84 * texture + 0.68 * rigid + 0.53 * attachment
    )
    opportunity = u(
        u(0.64 * sky_target + 0.5 * proven + 0.4 * opaque)
        * u(0.37 + 0.96 * likely_air)
        * u(1.21 - 0.7 * shine - 0.45 * ring)
    )
    softlink = u(0.45 * cover + 0.82 * proven) * u(
        0.52 + 0.55 * likely_air + 0.3 * alone
    )
    return np.column_stack(
        [
            opening,
            detail,
            likely_air,
            road,
            texture,
            steady,
            stems,
            reflection,
            speck,
            first,
            risky,
            preserve,
            standby,
            opportunity,
            softlink,
            moving,
            sky_target,
            opaque,
            attachment,
            shine,
            brush,
            rigid,
        ]
    )


def ranking(Z, p):
    (
        opening,
        detail,
        air,
        road,
        texture,
        steady,
        stems,
        reflection,
        speck,
        first,
        risky,
        preserve,
        standby,
        opportunity,
        softlink,
        moving,
        body,
        opaque,
        attachment,
        shine,
        brush,
        rigid,
    ) = Z.T
    base = np.maximum(opening * (1.0 - p["mix"] * standby), detail * p["add"])
    weight = u(1.0 - p["trust"] * preserve)
    structure = np.maximum.reduce(
        [
            p["stationary"] * steady,
            p["leaves"] * stems,
            p["initial"] * first,
            p["attachment"] * risky,
        ]
    )
    upper = u(
        np.maximum.reduce(
            [structure * weight, p["lights"] * reflection, p["small"] * speck]
        )
    )
    danger = u(
        np.maximum.reduce(
            [
                road * p["road"],
                texture * p["terrain"] * u(1.18 - p["moving"] * moving),
                brush * attachment * p["drift"] * u(1.22 - moving),
            ]
        )
    )
    veto = np.maximum(upper, danger)
    calm = u((1.0 - 1.9 * veto) * (1.0 - 0.7 * shine))
    gain = 1.0 + calm * (
        p["gain"] * opportunity
        + p["rescue"] * softlink * air
        + p["hover"] * body * opaque
        + p["tiny"] * air * moving
    )
    adjusted = base * (1.0 - veto)
    r = adjusted * gain / np.maximum(1e-08, 1.0 + adjusted * (gain - 1.0))
    t = p["cut"]
    return np.round(u(r * (1.0 - t) / np.maximum(1e-08, t + (1.0 - 2.0 * t) * r)), 6)


def boxes(z, s):
    return merge(
        [
            [float(v), *map(float, a[:4])]
            for a, v in zip(z, s, strict=True)
            if v >= 0.001
        ],
        [],
    )


def process(z, profiles):
    if not len(z):
        return {k: [] for k in profiles}
    u = ingredients(z)
    return {k: boxes(z, ranking(u, v)) for k, v in profiles.items()}
