# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Supplementary bright-sky route. Keep hovering silhouettes when surroundings are consistent with sky."""

import numpy as np

from .air10 import boxes, ingredients, ranking, u


def cues(x):
    z = ingredients(x)
    (
        _,
        _,
        w,
        h,
        o,
        v,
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
    ) = x.T
    paint = u((dark - 5.0) / 12.0) * u((dark - light + 5.0) / 16.0)
    bare = u(1.13 - 2.9 * border - 2.6 * remote) * u((26.0 - sd) / 19.0)
    open_air = u(np.maximum(sky, 0.75 * soft + 0.25 * surround) * 1.5) * u(
        1.15 - 0.95 * np.maximum(street, water) - 0.77 * building
    )
    grown = u(np.maximum(0.83 * soft, 0.94 * near) * 1.4) * u(
        1.18 - 0.83 * np.maximum(street, water) - 0.65 * building
    )
    smooth = u(0.47 * open_air + 0.8 * bare) * u((level - 47) / 73.0)
    change = u(
        np.maximum.reduce(
            [
                0.98 * u((c - 0.03) * 2.87),
                u((k - 0.03) * 2.81),
                u((f - 0.03) * 2.86),
                0.85 * u((a - 0.13) * 2.53),
            ]
        )
    )
    stale = (
        u((0.41 - np.maximum.reduce([a, g, d])) * 3.4)
        * u(1.07 - 1.6 * np.maximum.reduce([c, k, f]))
        * u(age * 0.5)
    )
    broad = u((area - 0.02) / 0.125)
    visible = u(1.15 * paint + 0.53 * change) * u(
        1.16 - 1.13 * u((light - dark) / 22.0)
    )
    strict = u(0.57 * change + 0.76 * bare + 0.24 * paint) * u(
        0.75 * grown + 0.61 * open_air + 0.38 * smooth
    )
    preserve = u((0.53 * visible + 0.67 * broad + 0.37 * change) * strict) * u(
        0.35 + 0.77 * bare + 0.5 * change
    )
    context = u(0.52 * open_air + 0.73 * bare + 0.31 * grown) * u(
        1.09 - 0.76 * building - 0.9 * water - 0.95 * street
    )
    clean = u(
        1.1 - 0.73 * u((light - dark + 4.0) / 13.0) - 0.36 * u((15.0 - dark) / 8.0)
    )
    useful = u(
        (0.42 * paint + 0.61 * change + 0.21 * broad)
        * u((level - 49) / 76.0)
        * u(1.03 - 1.85 * border)
    )
    static = u(stale * (0.46 + 0.87 * (1.0 - bare) + 0.51 * (1.0 - open_air))) * u(
        1.16 - 0.91 * bare * paint * open_air
    )
    plausible = u(1.08 - 1.7 * border - 0.95 * remote) * u(
        0.25 + 0.81 * open_air + 0.23 * smooth
    )
    clean_move = (
        u(useful * clean) * u(0.4 + 0.9 * context) * u(0.8 * change + 0.53 * bare)
    )
    return np.column_stack(
        [z, preserve, context, static, clean_move, open_air, clean, change, plausible]
    )


def confidence(z, p):
    if p.get("classic"):
        return ranking(z[:, :22], p)
    (
        o,
        v,
        air,
        road,
        texture,
        steady,
        stems,
        reflection,
        speck,
        first,
        risky,
        trust,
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
        preserve,
        context,
        static,
        clean_move,
        open_air,
        clean,
        change,
        plausible,
    ) = z.T
    base = np.maximum(o * u(1.0 - p["mix"] * standby), v)
    exposed = u(0.42 * preserve + 0.55 * context + 0.34 * air + 0.31 * open_air)
    floor = u(p["land"] * texture) * u(1.1 - p["shift"] * moving)
    poles = u(
        np.maximum.reduce(
            [
                steady * p["firm"],
                static * p["template"],
                risky * p["risk"],
                first * p["cold"],
            ]
        )
    )
    leafy = u(
        np.maximum(stems, brush * attachment * (1.09 - 0.86 * change)) * p["leaf"]
    )
    anchor = u(np.maximum(poles, leafy) * u(1.0 - p["give"] * preserve * clean))
    weak = u(np.maximum(reflection * p["glint"], speck * p["dust"]))
    gate = u(np.maximum.reduce([anchor, floor, p["traffic"] * road, weak]))
    recover = (
        u(p["keep"] * exposed)
        * u(0.23 + preserve * 0.87 + 0.3 * trust)
        * u(1.13 - static * 1.7)
    )
    veto = gate * u(1.0 - recover)
    gain = 1.0 + u(1.0 - veto * 2.35) * (
        p["move"] * clean_move
        + p["sky"] * opportunity * plausible * clean
        + p["open"] * preserve * context * clean
    )
    revised = base * (1.0 - veto)
    r = revised * gain / np.maximum(1e-08, 1.0 + revised * (gain - 1.0))
    t = p["cut"]
    return np.round(u(r * (1.0 - t) / np.maximum(1e-08, t + (1.0 - 2.0 * t) * r)), 6)


def process(z, profiles):
    if not len(z):
        return {k: [] for k in profiles}
    u = cues(z)
    return {k: boxes(z, confidence(u, v)) for k, v in profiles.items()}


__all__ = ["boxes", "u"]
