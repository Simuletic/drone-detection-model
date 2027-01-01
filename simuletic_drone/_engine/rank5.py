# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Rescore a current physical observation. Persistence alone can never put a box in an empty frame."""

import numpy as np

from .fusion3 import merge


def unit(x):
    return np.clip(x, 0.0, 1.0)


def cues(z):
    if not len(z):
        return np.empty((0, 13))
    (
        x,
        y,
        w,
        h,
        watch,
        wide,
        sparse,
        day,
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
    ) = z.T
    smooth = (
        unit((19.0 - edge) / 14.0)
        * unit((20.0 - touch) / 14.0)
        * unit((0.2 - occupancy) / 0.142)
        * unit((45.0 - std) / 31.0)
    )
    upper = unit(0.53 * sky + 0.63 * broad)
    shade = unit((light - 53) / 58.0)
    size = unit((width - 1.6) / 2.75) * unit((height - 1.1) / 2.2)
    independent = smooth * shade * size
    skyspot = unit(0.64 * upper + 0.36 * independent + 0.26 * upper * independent)
    valid = unit((contrast - 6.0) / 19.0) * size
    airborne = skyspot * valid * unit(0.37 + 0.72 * independent + 0.26 * upper)
    evidence = unit(np.maximum(0.83 * now + 0.42 * past, surprise * 0.9 + glide * 0.54))
    strong = unit((sparse - 0.53) / 0.34)
    static = unit(0.83 * fixed + 0.32 * recur * connected)
    active = unit(
        (0.2 + 0.67 * evidence + 0.54 * glide + 0.5 * far) * (0.24 + 0.76 * valid)
    )
    velocity = unit(0.48 * drift + 0.97 * glide) * unit(1.05 - 0.89 * static)
    fresh = np.maximum(active * unit((1.0 - static) * 1.32), velocity)
    objectlike = unit((width - 10.0) / 21) * unit((height - 4.0) / 7.0)
    noisy = unit((std - 9.0) / 20.0 + (edge - 7.0) / 18.0 + (touch - 7.0) / 18.0)
    low = unit((v - 0.22) / 0.43) * (1.0 - upper)
    likely = unit(1.0 - 0.86 * vehicle)
    risky = unit((vehicle - 0.22) / 0.4)
    consent = unit(1.0 - 0.89 * risky)
    arrived = unit(0.42 * surprise + 0.51 * past + 0.56 * far + 0.43 * glide)
    protected = (
        strong
        * objectlike
        * unit(0.34 + 0.51 * arrived + 0.49 * velocity + 0.36 * upper)
        * unit(1.0 - 0.95 * rigid)
        * unit(1.0 - 0.8 * literal)
    )
    guard = unit(fixed * 1.35 + 0.9 * rigid + 0.25 * literal * connected) * (
        1.0 - protected * 0.91
    )
    guard = np.maximum(
        guard,
        unit(recur * 0.84) * noisy * unit((0.76 - sparse) / 0.36) * (1.0 - airborne),
    )
    settled = unit((recur - 0.47) / 0.41) * unit((mean - 0.36) / 0.47)
    weak_anchor = (
        settled
        * unit((0.46 - sparse) / 0.27)
        * (1.0 - 0.91 * unit(surprise * 1.35))
        * unit(0.75 + count * 0.18)
    )
    guard = np.maximum(guard, weak_anchor)
    primary = np.maximum(
        watch, sparse * np.maximum(0.51 * objectlike + 0.6 * strong, upper)
    )
    primary = unit(primary) * consent
    alternate = np.maximum(wide, day * (0.38 + 0.62 * independent))
    coverage = np.maximum(airborne, upper * unit(0.17 + 0.85 * valid))
    lift = np.maximum(coverage, independent * 0.47)
    trusted = np.maximum(
        unit((sparse - 0.09) / 0.51), unit((watch - 0.32) / 0.51) * objectlike
    )
    other = unit((0.37 + 0.65 * noisy) * low + 0.91 * vehicle) * (1.0 - 0.87 * coverage)
    nonair = unit((1.0 - coverage) * (1.0 - 0.68 * glide) * (0.32 + 0.68 * noisy))
    weak = unit((0.93 - strong) * 0.87) * (1.0 - 0.57 * airborne)
    boost_reliability = unit(
        1.0 - settled * unit((0.63 - sparse) / 0.31) * (1.0 - 0.67 * velocity)
    )
    continuity = np.maximum(
        glide * 0.96, unit(0.43 * prior + 0.25 * drift + 0.32 * glide)
    )
    crossing = (
        unit(1.35 * glide)
        * valid
        * unit(1.13 - 1.09 * static)
        * unit(0.54 + objectlike * 0.43 + 0.51 * coverage)
    )
    moving = unit((0.61 * crossing + 0.51 * trusted + 0.59 * coverage) * fresh)
    boost = np.maximum(moving, coverage * unit(0.61 + prior * 0.45)) * boost_reliability
    continuity *= boost_reliability
    early = (count < 1).astype(float)
    return np.column_stack(
        [
            primary,
            alternate * boost_reliability,
            coverage,
            lift,
            boost,
            consent,
            guard,
            other,
            weak,
            nonair,
            continuity,
            crossing,
            early,
        ]
    )


def grade(q, opt):
    if not len(q):
        return np.empty(0)
    (
        primary,
        alternate,
        coverage,
        lift,
        boost,
        consent,
        guard,
        other,
        weak,
        nonair,
        continuity,
        crossing,
        early,
    ) = q.T
    edge = opt["floor"]
    alt = (
        alternate
        * unit(opt["open"] * lift + edge * (1.0 - lift) + opt["path"] * crossing)
        * consent
    )
    raw = np.maximum(primary, alt)
    harm = np.maximum(guard * opt["wall"], other * opt["ground"] * (0.46 + 0.56 * weak))
    harm = np.maximum(harm, nonair * opt.get("clutter", 0.0) * weak)
    harm = np.maximum(harm, early * (1.0 - coverage) * opt.get("initial", 0.0) * weak)
    score = raw * (1.0 - unit(harm))
    power = (
        1.0
        + opt["sensitivity"] * boost * (0.56 + 0.61 * coverage)
        + opt["path"] * 3.1 * crossing
        + opt["continuity"] * continuity * coverage
    )
    return np.round(unit(power * score / (1.0 + (power - 1.0) * score)), 6)


def boxes(z, s):
    if not len(z):
        return []
    candidates = [[float(p), *map(float, v[:4])] for p, v in zip(s, z) if p >= 0.001]
    results = []
    for b in sorted(candidates, reverse=True):
        score, x, y, w, h = b
        if any(
            (
                s >= max(0.5, score - 0.21)
                and u > w * 2.15
                and (v > h * 1.85)
                and (u >= 54)
                and (abs(x - p) < 0.48 * u)
                and (abs(y - q) < 0.48 * v)
                for s, p, q, u, v in candidates
            )
        ):
            continue
        results.append(b)
    return merge(results, [])


def decide(z, p):
    return boxes(z, grade(cues(z), p))
