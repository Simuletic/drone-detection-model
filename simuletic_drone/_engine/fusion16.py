# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Additive daylight fusion. Every retained v15 box stays in its original place in the list."""

import numpy as np

from .fusion3 import similar
from .gate15 import decision, encode, select
from .signals16 import clip, predict, summarize


def describe(short, policy):
    x = encode(short[:, :36])
    base = decision(x, policy)
    x[:, 0] = 1.0
    passed = decision(x, policy) >= 0.5
    x[:, 0] = base
    return (x, passed)


def context(short, enc, passed):
    sky, water, street, building, trees = short[:, 36:41].T
    multi, early = (short[:, 6], short[:, 5])
    firm = enc[:, 11]
    repeats = enc[:, 23]
    corroborated = short[:, 8]
    busy = np.maximum(building, trees)
    stable = (firm > 0.8) & (enc[:, 10] > 0.65) & (repeats >= 1)
    repeated = (repeats >= 2) & (firm > 0.66)
    return np.column_stack(
        [
            multi,
            early,
            sky,
            busy,
            stable,
            repeated,
            firm,
            corroborated,
            passed,
            enc[:, 14],
            np.maximum(street, water),
            enc[:, 12],
        ]
    )


def upper(a, rules):
    m, e, sky, rough, still, repeated, firm, seen, passed, size, street, motion = a.T
    valid = (passed > 0) & ((sky <= rules["sky"]) | (rough >= rules["rough"]))
    allow = valid & (m >= 0.5)
    if rules.get("guard"):
        allow &= (still == 0) & (repeated == 0) | (seen >= rules["strong"])
        allow &= (street < rules["traffic"]) | (seen >= rules["pair"])
    if rules.get("early", 0):
        use = valid & (e >= rules["early"]) & (repeated == 0) & (still == 0)
        use &= (rough > 0.15) | (motion > 0.11)
        allow |= use
        return np.where(allow, np.maximum(m, e * 0.93).clip(0.5, 1.0), 0.0)
    return np.where(allow, m, 0.0)


def shortlist(wide, tracks, verifier):
    m = wide
    multi, fine = m[:, 4:6].T
    sky, water, street, wall, trees, bird = m[:, 6:12].T
    warm = clip(m[:, 17])
    a, b, c, d, e, f, g, j, k = m[:, 27:36].T
    change = np.maximum.reduce([c, k, f])
    diff = np.maximum.reduce([a, d, g])
    movement = clip(np.maximum((change - 0.035) * 2.95, (diff - 0.17) * 1.98))
    anchored = clip((0.55 - diff) * 2.6) * clip((0.24 - change) * 6.0) * warm
    enter = clip(np.maximum((c - 0.035) * 3.2, (a - 0.15) * 1.94))
    link, displaced, support, travel, fixed, exact, last, recent = tracks.T
    day = m[:, 58]
    context = np.maximum(wall, trees)
    scene = np.maximum(street, water)
    strong = np.maximum(multi, fine * 0.87)
    repeat = m[:, 55]
    size = np.max(m[:, 2:4], axis=1)
    paired = clip(
        0.65 * np.sqrt(np.minimum(day, strong)) + 0.35 * np.sqrt(fine * multi)
    )
    continuity = clip(0.54 * displaced + 0.31 * link + 0.11 * travel + 0.25 * recent)
    hover = clip(enter * (0.46 + 0.41 * link + 0.16 * support))
    confidence = (
        predict(summarize(m, tracks), verifier)
        if verifier is not None
        else np.zeros(len(m))
    )
    return np.column_stack(
        [
            strong,
            multi,
            fine,
            day,
            sky,
            context,
            scene,
            warm,
            movement,
            anchored,
            continuity,
            hover,
            repeat,
            size,
            paired,
            confidence,
            exact,
            link,
            enter,
            displaced,
            bird,
        ]
    )


def recovery(t, rules):
    (
        best,
        multi,
        fine,
        day,
        sky,
        rough,
        road,
        warm,
        motion,
        anchored,
        trail,
        hover,
        tight,
        size,
        paired,
        verified,
        exact,
        link,
        enter,
        displaced,
        bird,
    ) = t.T
    flying = clip(0.68 * trail + 0.48 * motion + 0.34 * hover)
    repeated = clip(0.59 * anchored + 0.46 * exact + 0.15 * clip(tight / 2.0))
    fixed = repeated * clip(1.16 - 0.79 * motion - 0.43 * enter)
    evidence = clip(0.31 * np.sqrt(best) + 0.28 * paired + 0.22 * flying + 0.19 * link)
    v = rules["network"]
    quality = v * verified + (1.0 - v) * evidence + rules["dynamic"] * flying
    quality -= rules["penalty"] * fixed + rules["street"] * road
    valid = (sky <= rules["sky"]) | (rough >= rules["rough"])
    valid &= (best >= rules["score"]) & (size >= rules["size"])
    valid &= (road < rules["traffic"]) | (day >= rules["pair"])
    valid &= (day >= rules["minimum"]) | (trail >= rules["trail"])
    valid &= (
        (motion >= rules["motion"])
        | (best >= rules["single"])
        | (trail >= rules["track"])
    )
    valid &= (fixed <= rules["fixed"]) | (day >= rules["strong"]) & (motion > 0.15)
    valid &= quality >= rules["cut"]
    return np.where(
        valid, 0.5 + 0.42 * clip(quality - rules["cut"]) + 0.038 * best, 0.0
    )


def priority(primary, extra, limit=32):
    boxes = list(primary)
    origin = ["v15"] * len(boxes)
    for row, name in sorted(extra, key=lambda a: a[0], reverse=True):
        if len(boxes) >= limit:
            break
        if any((similar(row, b) for b in boxes)):
            continue
        rank = min(float(row[0]), boxes[-1][0] if boxes else 1.0)
        boxes.append([rank, *map(float, row[1:])])
        origin.append(name)
    return (boxes, origin)


def boxes(raw, active):
    return [[float(r[active]), *map(float, r[:4])] for r in raw if r[active] >= 0.5]


def block(raw, passed, candidates):
    veto = [[1.0, *r[:4]] for r in raw[~passed]]
    return np.array(
        [any((similar([1.0, *r[:4]], v) for v in veto)) for r in candidates], bool
    )


def append_frame(base, short, upper_ranks, wide, lower_ranks):
    extra = [
        ([float(s), *map(float, r[:4])], "v9" if r[6] >= 0.5 else "v3")
        for r, s in zip(short, upper_ranks, strict=True)
        if s >= 0.5
    ]
    extra += [
        ([float(s), *map(float, r[:4])], "recovery")
        for r, s in zip(wide, lower_ranks, strict=True)
        if s >= 0.5
    ]
    return priority(base, extra)


def build(raw, bounds, wide, steps, tracks, policy, verifier):
    enc, passed = describe(raw, policy)
    short_features = context(raw, enc, passed)
    lower_features = shortlist(wide, tracks, verifier)
    veto = np.zeros(len(wide), bool)
    main = []
    for lo, hi, a, b in zip(
        bounds[:-1], bounds[1:], steps[:-1], steps[1:], strict=True
    ):
        kept = select(raw[lo:hi], enc[lo:hi, 0])
        main.append([x for x in kept if x[0] >= 0.5])
        if np.any(~passed[lo:hi]):
            veto[a:b] = block(raw[lo:hi], passed[lo:hi], wide[a:b])
    return (main, short_features, lower_features, veto)


def proposal(a, b, veto, policy):
    if policy.get("network", 0) > 0 and len(b) and (not np.any(b[:, 15])):
        raise ValueError("This profile needs a verifier")
    fast = upper(a, policy)
    slow = recovery(b, policy) if policy.get("recover") else np.zeros(len(b))
    return (fast, np.where(veto, 0.0, slow))
