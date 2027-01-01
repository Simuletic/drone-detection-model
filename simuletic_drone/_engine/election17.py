# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Independent high-frequency detector and track agreement for operator alerts.
Use this after the previous point and track features have been computed.
"""

from math import hypot

import numpy as np

from .twin17 import filterboxes, merge


def legacy(cols, boxes, resolved, linked, delayed, sky):
    arr = lambda subset: np.array([float(b in subset) for b in boxes], "f")
    clear = arr(resolved)
    conv = arr(linked)
    either = arr(delayed)
    return extend(cols, clear, conv, either, sky)


def extend(cols, clear, conv, either, sky):
    add = cols.copy()
    add.update(
        clear=clear,
        confirmed=conv,
        paired=either,
        airspace=sky,
        inside=sky * cols["compact"],
        earlier=conv * cols["independent2"],
        pairedFlow=either * cols["independent2"],
        hardAware=clear * cols["cnn"],
        trustedPair=either * (0.5 * cols["twoHeads"] + 0.5 * cols["trusted"]),
        skyLink=sky * either,
        skyMatch=sky * cols["supported"],
        fast=cols["pace"] * cols["trusted"],
        independentMotion=np.maximum(cols["pace"], cols["trackVerified"]),
        indirect=cols["pace"] * cols["highPair"],
        detailed=cols["compact"] * np.maximum(cols["verified"], cols["pace"]),
    )
    return add


points = (
    "rank",
    "match",
    "local",
    "active",
    "consistent",
    "even",
    "extended",
    "clipped",
    "travel",
    "ground",
    "spread",
    "recent",
    "post",
    "near",
    "bright",
    "moving",
    "aligned",
    "coupled",
)


def longpath(nodes, others, width, assoc, region):
    items = []
    order = []
    for i, x, y, d, p, r, c in nodes:
        if region[i] < 0.3 or c < 0.28 or r < 0.52:
            continue
        incoming = []
        for t, frame in others:
            if not t:
                continue
            age = abs(t)
            found = []
            for j, u, v, s, P, R, C in frame:
                if C < 0.26 or R < 0.45:
                    continue
                ratio = (min(s, d) + 1.5) / (max(s, d) + 1.5)
                if ratio < 0.43:
                    continue
                dx = (u - x) / t
                dy = (v - y) / t
                speed = hypot(dx, dy)
                if speed > width * 0.047 + 1.55 * d:
                    continue
                confidence = C * min(1.0, ratio * 1.38)
                found.append((confidence, t, dx, dy, C))
            incoming.extend(sorted(found, reverse=True)[:2])
        if len(incoming) < 2:
            continue
        gain = 0.0
        best = None
        for strength, t, dx, dy, poss in incoming:
            sets = {}
            scale = 1.27 + 0.12 * d + 0.16 * hypot(dx, dy)
            for weight, age, u, v, cred in incoming:
                diff = hypot(u - dx, v - dy)
                if diff > scale * 2.15:
                    continue
                value = weight * min(1.0, scale / (diff + 0.001))
                if age not in sets or sets[age] < value:
                    sets[age] = value
            if len(sets) < 2:
                continue
            yield0 = sum(sets.values()) + 0.33 * max(sets.values())
            if yield0 > gain:
                gain = yield0
                best = (sets, dx, dy)
        if best is None:
            continue
        hits, dx, dy = best
        T = sorted(hits.values(), reverse=True)
        moving = min(1.0, hypot(dx, dy) / 3.0)
        early = max([s for t, s in hits.items() if t > 0] + [0.0])
        prior = max([s for t, s in hits.items() if t < 0] + [0.0])
        closely = max([s for t, s in hits.items() if abs(t) <= 2] + [0.0])
        all4 = sum(T[:4]) / 4.0
        long4 = min(1.0, sum(T) / 4.3)
        peak = sum(T[:2]) * 0.5
        speed = min(1.0, (abs(dx) + abs(dy)) * 1.12)
        items.append(
            [
                p,
                peak,
                c,
                min(1.0, len(T) / 5.0),
                T[1],
                all4,
                long4,
                max(T),
                moving * peak,
                region[i],
                min(1.0, d / 10.0),
                prior,
                early,
                closely,
                r,
                speed * all4,
                prior * 0.5 + early * 0.5,
                assoc[i],
            ]
        )
        order.append(i)
    return (np.asarray(order, "i"), np.asarray(items, "f").reshape(-1, len(points)))


def weights(X):
    return {k: X[:, n] for n, k in enumerate(points)}


def respond(items, columns, point_ids, point_x, config):
    chosen = []
    extra = []
    raw = items["boxes"]
    peaks = items["dense"]
    for name, p in config.items():
        ids = filterboxes(columns, p["evidence"])
        if p["add"] is not None:
            selected = filterboxes(weights(point_x), p["add"])
            ex = merge(raw, peaks, ids, [int(point_ids[j]) for j in selected])
            extra.append((name, [peaks[t] for t in ex]))
        chosen.append((name, ids))
    return (dict(chosen), dict(extra))


def associated(boxes, peaks):
    m = []
    for b in peaks:
        _, x, y, w, h = b
        rank = max(
            [
                a[0]
                for a in boxes
                if hypot(a[1] - x, a[2] - y) < max(5.0, min(24.0, max(w, h) * 0.75))
            ]
            + [0.0]
        )
        m.append(rank)
    return m
