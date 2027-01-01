# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Preserve fast aerial responses. Demand stronger support on a new view or near fixed clutter."""

import numpy as np

from .fly6 import unit


def screen(X, a):
    (
        raw,
        alt,
        loose,
        safe,
        gate,
        opening,
        bridge,
        learn,
        trust,
        trusthi,
        motion,
        stable,
        terrain,
        initial,
        traffic,
        road,
        normal,
        history,
        occupant,
        color,
        air,
        score,
        primary,
        wide,
        day,
        sparse,
        reliable,
        large,
        grounded,
        clean,
    ) = a.T
    (
        x,
        y,
        w,
        h,
        watch,
        full,
        sp,
        dy,
        fixed,
        connected,
        recur,
        rigid,
        literal,
        mean,
        vehicle,
        u,
        v,
        width,
        height,
        sky,
        broad,
        detail,
        count,
        light,
        std,
        edge,
        touch,
        contrast,
        dark,
        occupancy,
        now,
        past,
        surprise,
        far,
        prior,
        glide,
        drift,
        stuck,
    ) = X[:, :38].T
    (
        last,
        earlier,
        peak,
        fixedscore,
        broadmove,
        slow,
        background,
        glide2,
        trail,
        run,
        link,
        velocity,
    ) = X[:, 38:].T
    strong = unit((sparse - 0.42) / 0.26)
    back = unit(0.77 * sky + 0.68 * broad)
    connectedSky = unit(back * clean)
    generous = unit(
        np.maximum(
            0.83 * strong + 0.23 * large, 0.64 * strong + 0.54 * history + 0.36 * bridge
        )
    )
    cold = (
        unit((3.5 - count) / 2.4)
        * unit(1.0 - 0.76 * motion - 0.73 * bridge)
        * unit((0.78 - sparse) / 0.37)
    )
    support = unit(0.42 * history + 0.78 * bridge + 0.62 * motion)
    solid = (
        unit((0.38 - score) / 0.22)
        * unit((0.68 - sparse) / 0.43)
        * unit(1.1 - 0.63 * support)
    )
    rigidness = unit(0.72 * fixed + 0.85 * rigid + 0.74 * literal)
    unmet = unit(np.maximum(0.78 * recur * mean, rigidness)) * (
        1.0 - unit(0.86 * surprise + 0.71 * bridge + 0.45 * far)
    )
    deficit = unit(0.92 * stable + 0.89 * unmet) * unit(
        1.0 - strong * unit(0.44 * clean + 0.53 * large + 0.5 * support)
    )
    early = unit(
        cold * (1.0 - generous * 0.65) * (1.0 - 0.75 * connectedSky) + 0.5 * initial
    )
    quiet = unit(
        np.maximum(deficit, solid * (1.0 - 0.65 * back)) * (1.0 - 0.7 * occupant)
    )
    invisible = unit((16.0 - contrast) / 9.0) * (1.0 - 0.75 * generous)
    uncertain = unit(np.maximum(early, quiet) + 0.51 * invisible)
    unsafe = unit(
        0.71 * unit((v - 0.41) / 0.31) * (1.0 - 0.91 * back)
        + 0.36 * (1.0 - back) * (1.0 - clean)
    ) * unit(1.0 - 0.6 * strong - 0.32 * support)
    conf = unit(0.57 * history + 0.76 * bridge + 0.56 * motion)
    travel = unit(conf * (0.38 + 0.38 * score + 0.32 * clean + 0.25 * air) * color)
    restore = unit(
        np.maximum(
            bridge * unit(0.37 + 0.72 * trusthi),
            motion * unit(0.18 + 0.64 * trust + 0.35 * history),
        )
        * (1.0 - 0.8 * traffic)
    )
    plain = unit(
        (1.0 - 0.83 * traffic)
        * (0.51 + 0.38 * generous + 0.46 * restore + 0.36 * opening)
    )
    pilot = np.maximum.reduce([day, sparse, watch * unit(0.46 + 0.74 * plain)]) * plain
    size = unit((width - 2.0) / 3.0) * unit((height - 1.3) / 2.0)
    isolated = unit(clean * unit(0.54 + back * 0.67) * unit(0.24 + 0.78 * color) * size)
    sustained = unit(
        np.maximum(0.85 * history + 0.46 * bridge, 0.96 * motion)
        * unit(0.42 + 0.51 * trusthi + 0.36 * isolated)
    )
    credibility = unit(1.1 - 0.9 * traffic - 0.69 * uncertain - 0.66 * unsafe)
    seeking = pilot * unit(0.58 + 0.65 * sustained) * credibility
    return np.stack(
        [
            uncertain,
            unsafe,
            early,
            quiet,
            pilot,
            travel,
            restore,
            sustained,
            seeking,
            isolated,
            credibility,
        ],
        axis=1,
    )


def combine(a, b, base, p):
    (
        uncertain,
        unsafe,
        early,
        quiet,
        pilot,
        travel,
        restore,
        sustained,
        seeking,
        isolated,
        credibility,
    ) = b.T
    (
        raw,
        alt,
        loose,
        safe,
        gate,
        opening,
        bridge,
        learn,
        trust,
        trusthi,
        motion,
        stable,
        terrain,
        initial,
        traffic,
        road,
        normal,
        history,
        occupant,
        color,
        air,
        score,
        primary,
        wide,
        day,
        sparse,
        reliable,
        large,
        grounded,
        clean,
    ) = a.T
    support = unit(0.36 * sustained + 0.43 * restore + 0.76 * isolated)
    power = 1.0 + p["boost"] * support * unit(0.24 + 0.81 * travel)
    rescue = power * seeking / (1.0 + (power - 1.0) * seeking)
    carry = np.maximum(
        rescue, pilot * p["keep"] * unit(0.42 + sustained + 0.35 * reliable)
    )
    carry *= unit(1.0 - 0.76 * traffic - 0.52 * stable)
    rank = np.maximum(base, carry)
    guard = np.maximum.reduce(
        [
            p["mute"] * uncertain,
            p["init"] * early,
            p["quiet"] * quiet,
            p["ground"] * unsafe,
        ]
    )
    return np.round(unit(rank * (1.0 - unit(guard))), 6)
