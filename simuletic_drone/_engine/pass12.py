# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal detector selection with a protected high-recall path for stationary silhouettes."""

import numpy as np

from .signal10 import boxes, confidence, cues, u


def context(X, policies):
    (
        x,
        y,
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
    ) = X[:, :36].T
    (
        length,
        mass,
        scale,
        external,
        green_rim,
        green_far,
        olive,
        green,
        coverage,
        dense,
        distant,
        line,
        same,
        void,
        edges,
        saturation,
        centre,
        deep,
        light2,
        tight,
        loose,
        repeat,
    ) = X[:, 36:].T
    z = cues(X[:, :36])
    primary = confidence(z, policies["perimeter"])
    extended = confidence(z, policies["airspace"])
    color = np.maximum(dark, deep)
    near_dark = u((color - 9.0) / 16.0) * u((dark - light + 8.0) / 16.0)
    dark_flight = u((color - 6.0) / 16.0) * u(
        (color - np.maximum(light, light2) + 7.0) / 18.0
    )
    change = np.maximum.reduce([c, k, f])
    appearance = np.maximum.reduce([a, g, d])
    displaced = u(np.maximum((change - 0.034) * 2.52, (appearance - 0.16) * 2.0))
    popped = u(
        np.maximum((np.maximum(c, k) - 0.045) * 2.76, (np.maximum(a, g) - 0.17) * 2.2)
    )
    full = u((0.6 * area + 0.4 * coverage - 0.017) / 0.096)
    alone = u((void - 0.68) * 3.56) * u(
        1.09 - 2.6 * line - 1.6 * same - 0.53 * u(edges * 5.0)
    )
    footprint = u((np.maximum(w, h) - 10.0) / 13.0)
    location = u(np.maximum(sky, 0.71 * soft + 0.29 * surround) * 1.5)
    waterroad = u(np.maximum(street, water) * 1.43)
    urban = u(np.maximum.reduce([street, water, 0.91 * building, 0.92 * trees]))
    slope = u((length - 0.71) * 2.8) * u(
        0.91 * mass + 0.46 * u((scale - 1.2) * 0.7) + 0.42 * u(external)
    )
    collar = u(1.45 * line + 1.9 * same + 1.43 * edges + 0.34 * u((dense - 6.0) / 17.0))
    recurrent = u((tight * 0.83 + loose * 0.095 + repeat * 0.58 - 0.85) * 0.31)
    still = u((0.37 - change) * 4.4) * u((0.59 - appearance) * 2.68) * u(0.64 * age)
    texture = u(0.55 * collar + 0.79 * slope + 0.29 * urban)
    leaf = u(3.2 * np.maximum(green, 0.56 * olive)) * u(6.0 * (green_far + green_rim))
    limb = u(0.72 * slope + 0.43 * collar + 0.37 * leaf) * u(
        0.7 * recurrent + 0.8 * still + 0.25 * u(3.0 * trees) + 0.72 * leaf
    )
    exposed = u(
        (0.42 * location + 0.84 * alone)
        * u(1.1 - 0.79 * waterroad - 0.76 * building - 0.59 * trees)
    )
    paint = u(0.27 + 0.66 * dark_flight + 0.41 * full) * u((level - 47) / 73.0)
    small = u((14.0 - np.maximum(w, h)) / 9.0)
    bright = u((np.maximum(light, light2) - color + 3.0) / 12.0)
    speck = u((17.0 - color) / 11.0) * u(
        0.68 * small + 0.59 * bright + 0.61 * u((0.12 - area) * 9.1)
    )
    sky_body = (
        u(0.56 * near_dark + 0.47 * full + 0.37 * footprint + 0.39 * displaced)
        * exposed
    )
    deflect = u(
        (0.89 * sky_body + 0.61 * near_dark * alone + 0.86 * displaced * footprint)
        * u(1.17 - 0.7 * leaf)
    )
    structure = u(np.maximum(still * texture, limb) * u(1.1 - 0.89 * deflect))
    weak = u(
        (0.82 * bright + 0.65 * speck)
        * u(0.52 + 0.38 * small + 0.54 * recurrent + 0.38 * collar)
    ) * u(1.11 - 0.75 * displaced * full)
    fixed = (
        u(0.54 * still + 0.82 * recurrent)
        * u(
            0.74 * speck
            + 0.21 * u((22.0 - color) / 17.0)
            + 0.43 * bright
            + 0.67 * collar
            + 0.49 * slope
            + 0.39 * leaf
        )
        * u(1.09 - 0.83 * deflect)
    )
    haze = u(
        u((23.0 - color) / 17.0) * u(0.62 * bright + 0.87 * recurrent + 0.51 * still)
    ) * u(1.0 - 0.86 * displaced)
    green_shape = u(
        leaf * (0.61 + 0.56 * recurrent + 0.31 * collar + 0.64 * still)
    ) * u(1.0 - 0.68 * footprint * displaced)
    stick = u(
        (0.45 * collar + 0.74 * slope)
        * u(1.2 - 0.84 * displaced)
        * u(0.52 * recurrent + 0.84 * still + 0.34 * trees)
    )
    trusted = u(
        0.3 * full
        + 0.85 * displaced
        + 0.39 * popped
        + 0.96 * sky_body
        + 0.95 * footprint * u(1.08 - 0.67 * still)
        + 0.46 * near_dark * exposed
    )
    rescue = u(
        (0.72 * sky_body + 0.6 * exposed * paint)
        * u(1.12 - 0.72 * bright - 0.41 * speck - 0.32 * slope)
    )
    visible = u(
        0.64 * near_dark
        + 0.51 * dark_flight
        + 0.38 * full
        + 0.74 * displaced
        + 0.52 * footprint
    )
    open_view = u(
        (0.4 * exposed + 0.68 * location + 0.46 * alone) * u(1.05 - 0.89 * urban)
    )
    dark_object = u(
        open_view
        * paint
        * u(0.37 + 0.64 * full + 0.64 * displaced)
        * u(1.09 - 0.88 * bright)
    )
    clearance = u(0.73 * trusted + 0.66 * open_view + 0.68 * footprint) * u(
        1.09 - 0.86 * waterroad
    )
    danger = u(
        (
            0.44 * still
            + 0.62 * recurrent
            + 0.39 * urban
            + 0.58 * collar
            + 0.28 * weak
            + 0.33 * (1.0 - displaced)
        )
        * u(1.03 - 0.85 * clearance)
    )
    return np.column_stack(
        [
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
        ]
    )


def rank(y, p):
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
    risk = np.maximum.reduce(
        [
            p["static"] * structure,
            p["fade"] * weak,
            p["recur"] * fixed,
            p["fog"] * haze,
            p["twig"] * green_shape,
            p["wire"] * stick,
        ]
    )
    mobility = u(0.71 * displaced + 0.46 * footprint + 0.41 * trusted + 0.74 * sky_body)
    retain = u(1.0 - p["safety"] * mobility)
    gate = u(np.maximum(risk, p["surface"] * waterroad * u(1.18 - 0.57 * mobility)))
    calm = primary * u(1.0 - gate * u(p["strict"] * retain))
    decide = np.maximum.reduce(
        [
            v,
            o * p["wide"],
            extended * p["free"] * u(0.33 + 0.89 * trusted + 0.25 * clearance),
        ]
    )
    extra = np.maximum.reduce(
        [
            p["limit"] * danger,
            gate * u(1.0 - p["save"] * mobility),
            p["light"] * bright * u(1.05 - 0.57 * displaced),
            p["dust"] * speck * u(1.02 - 0.36 * displaced),
        ]
    )
    b = u(decide * (1.0 - u(extra)))
    gain = 1.0 + (
        p["recover"] * rescue
        + p["air"] * dark_object
        + p["lift"] * trusted * open_view * visible
    ) * u(1.0 - 1.5 * extra)
    r = b * gain / np.maximum(1e-08, 1.0 + b * (gain - 1.0))
    t = p["cut"]
    expanded = u(r * (1.0 - t) / np.maximum(1e-08, t + (1.0 - 2.0 * t) * r))
    if "body" in p:
        airborne = u(
            displaced * u(1.09 - 0.84 * recurrent)
            + 0.75 * sky_body * alone
            + 0.9 * dark_object * u(1.14 - 0.88 * texture)
        )
        sticking = u(0.6 * fixed + 0.64 * structure + 0.52 * green_shape + 0.41 * stick)
        locked = u(
            (0.64 * texture + 0.34 * urban + 0.61 * weak + 0.28 * bright)
            * u(0.68 * recurrent + 0.89 * still)
        )
        solid = u(airborne + 0.68 * open_view * near_dark * u(1.0 - slope))
        edge = u(
            (0.92 * texture + 0.21 * green_shape + 0.55 * waterroad)
            * u(1.16 - 0.76 * open_view)
        )
        hard = u(
            np.maximum.reduce(
                [sticking * p["body"], locked * p["lock"], green_shape * p["leaves"]]
            )
            * u(1.04 - p["escape"] * solid)
        )
        grain = u(
            (speck * 0.66 + bright * 0.4 + weak * 0.6)
            * u(1.04 - 0.64 * full * displaced)
        )
        scale = u(1.0 - p["damping"] * hard)
        calm = calm * scale
        expanded = expanded * u(
            1.0
            - np.maximum.reduce(
                [
                    hard,
                    p["edges"] * edge * u(1.12 - 0.91 * displaced),
                    p["noise"] * grain * u(1.16 - 0.81 * airborne),
                ]
            )
        )
        support = (
            u(1.13 - 1.6 * hard)
            * u(1.11 - p["open"] * edge)
            * u(1.07 - p["luma"] * grain)
        )
        lift = 1.0 + p["boost"] * u(
            (0.74 * displaced + 0.68 * dark_object + 0.48 * sky_body) * u(0.65 + alone)
        ) * open_view * u(1.0 - 1.4 * hard)
        hold = np.maximum(o * p["second"], v) * support
        extra = hold * lift / np.maximum(1e-08, 1.0 + hold * (lift - 1.0))
        expanded = np.maximum(expanded, extra * p["minimum"])
    return np.round(np.maximum(calm, expanded), 6)


def classify(x, policies, models):
    if not len(x):
        return {k: [] for k in models}
    z = context(x, policies)
    return {k: boxes(x, rank(z, p)) for k, p in models.items()}


__all__ = ["boxes", "u"]
