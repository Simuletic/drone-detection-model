# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal and two-sample buffered scoring for one fixed camera at five observations per second."""

from math import hypot

import numpy as np

from .aerial17 import optical
from .flow17 import names as flow_names
from .interact17 import expand
from .notify16 import Notices
from .policy17 import clip, features, with_history


def vector(boxes, z, a, logits):
    f = features(boxes, z, a, {"hard-09": logits})
    return optical(expand(with_history(f, np.zeros((len(boxes), 5), np.float32))), z)


def prepare(boxes, width, f, motion):
    """Fixed-size records for motion comparison. Normalize distances to a 1280px image width."""
    if not len(boxes):
        return []
    k = 1280.0 / width
    m = dict(zip(flow_names, motion.T))
    rank = f["rank"]
    cnn = f["hard-09"]
    E = f["energy"]
    high = f["high"]
    size = np.array([max(q[3], q[4]) * k for q in boxes])
    ridge = 0.45 * f["edge_at_scale"] + 0.3 * f["isolated"] + 0.25 * f["rolloff"]
    peak = 0.45 * m["island"] + 0.55 * m["sharpRise"]
    advect = np.maximum(0.74 * m["recent_drifts"], m["long_drifts"])
    terrain = np.minimum(m["recent_joins"], m["long_joins"])
    relative = 0.58 * m["long_novel"] + 0.42 * m["long_extra"]
    background = clip((m["ringStd"] - 1.6) / 8.5)
    blur = clip((0.28 - f["acutance"]) / 0.21)
    quiet = 1.0 - clip((relative - 0.14) / 0.52)
    risk = clip(
        np.maximum.reduce([0.99 * advect, 0.92 * terrain, quiet * background])
    ) * (1.0 - 0.55 * peak)
    risk2 = np.maximum(risk, quiet * (1.0 - peak) * (0.36 + 0.64 * blur))
    q = clip(
        0.24 * rank
        + 0.12 * high
        + 0.18 * cnn
        + 0.23 * ridge
        + 0.12 * peak
        + 0.11 * f["shape"]
    )
    strength = clip(0.22 * high + 0.26 * rank + 0.14 * cnn + 0.13 * peak + 0.25 * ridge)
    trust = clip(q - 0.35 * risk2 - 0.24 * (1.0 - clip((E - 6) / 17)))
    local = clip(0.4 * peak + 0.22 * ridge + 0.23 * relative + 0.15 * cnn)
    return [
        (
            i,
            b[1] * k,
            b[2] * k,
            float(size[i]),
            float(rank[i]),
            float(high[i]),
            float(cnn[i]),
            float(E[i]),
            float(peak[i]),
            float(ridge[i]),
            float(risk[i]),
            float(risk2[i]),
            float(q[i]),
            float(trust[i]),
            float(local[i]),
            float(relative[i]),
            float(strength[i]),
        )
        for i, b in enumerate(boxes)
    ]


signals = (
    "rank",
    "high",
    "cnn",
    "hardEdge",
    "edge",
    "small",
    "strong",
    "notDim",
    "prompt",
    "clean",
    "pair",
    "tightPair",
    "highPair",
    "length",
    "smooth",
    "pace",
    "compact",
    "brightTrack",
    "path",
    "firm",
    "independent",
    "independent2",
    "dynamic",
    "ownDetail",
    "sure",
    "trusted",
    "local",
    "near",
    "quality",
    "energy",
)


def trails(center, others):
    """Return one row per current box. Other frames can be empty, their time offsets stay intact."""
    dest = []
    for (
        i,
        x,
        y,
        d,
        r,
        h,
        cnn,
        energy,
        peak,
        ridge,
        risk,
        risk2,
        q,
        trust,
        local,
        relative,
        strength,
    ) in center:
        active = []
        chain = 0.0
        best = 0.0
        near = 0.0
        trusted = 0.0
        bestClose = 0.0
        support = 0.0
        bright = 0.0
        for t, frame in others:
            if not t or not frame:
                continue
            age = abs(t)
            this = 0.0
            choices = []
            for j, u, v, s, R, H, N, e, P, G, F, F2, Q, T, L, A, S in frame:
                if e < 4.0:
                    continue
                small = min(d, s)
                ratio = (small + 2.0) / (max(s, d) + 2.0)
                if ratio < 0.3:
                    continue
                dx = (u - x) / t
                dy = (v - y) / t
                speed = hypot(dx, dy)
                if speed > min(178.0, 65.0 + 1.9 * small):
                    continue
                prox = min(1.0, (15.0 + 1.88 * small) / (speed + 0.1))
                same = min(1.0, 1.32 * ratio)
                sane = same * (0.45 + 0.55 * prox)
                adj = max(0.56, 1.0 - 0.095 * (age - 1))
                core = 0.39 + 0.61 * T
                score = core * adj * sane
                this = max(this, score)
                if age <= 2:
                    best = max(best, score)
                    near = max(near, prox * same * adj)
                    trusted = max(trusted, adj * sane * T)
                    if speed <= max(10.0, 2.55 * small):
                        bestClose = max(best, core * adj * same)
                choices.append((score, dx, dy, same, T, t, speed, prox, S))
            support += this
            if this:
                active.extend(sorted(choices, reverse=True)[:3])
        smooth = 0.0
        pace = 0.0
        compact = 0.0
        triad = 0.0
        steady = 0.0
        longest = 0.0
        for j, (a, dx, dy, fit, T, t, s, px, st) in enumerate(active):
            count = 0.0
            for k, (b, ux, uy, agree, U, g, sp, py, st2) in enumerate(active):
                if g == t:
                    continue
                rel = hypot(ux - dx, uy - dy)
                scale = 1.6 + min(8.0, d * 0.2) + 0.14 * min(s, sp)
                coherence = min(1.0, scale / (rel + 0.01))
                uniform = min(
                    1.0, (1.25 + min(5.0, d * 0.11) + 0.09 * min(s, sp)) / (rel + 0.01)
                )
                dist = max(abs(t), abs(g))
                adjacent = 1.0 - 0.065 * max(0, dist - 2)
                balance = min(agree, fit) * adjacent
                weight = (0.35 + 0.65 * max(T, U)) * balance
                path = coherence * weight
                triad = max(triad, coherence * balance)
                smooth = max(smooth, path)
                pace = max(pace, path * min(1.0, min(s, sp) / 2.5))
                compact = max(compact, uniform * weight * min(px, py))
                bright = max(bright, coherence * balance * max(st, st2))
                steady = max(steady, min(a, b) * uniform)
                count += coherence * agree * (0.42 + 0.58 * U)
            longest = max(longest, min(1.0, count / 2.5) * (0.35 + 0.65 * T) * fit)
        length = min(1.0, support / 2.85)
        clean = max(0.0, q - 0.53 * risk2)
        firm = max(
            0.0,
            min(1.0, 0.51 * smooth + 0.26 * compact + 0.23 * longest - 0.52 * risk2),
        )
        sure = max(
            0.0, min(1.0, 0.43 * trusted + 0.25 * compact + 0.32 * trust - 0.27 * risk)
        )
        dest.append(
            [
                r,
                h,
                cnn,
                peak,
                ridge,
                min(1.0, d / 9.0),
                min(1.0, max(0.0, (energy - 8.0) / 29.0)),
                min(1.0, max(0.0, (energy - 5.0) / 12.0)),
                strength,
                clean,
                best,
                bestClose,
                trusted,
                length,
                smooth,
                pace,
                compact,
                bright,
                triad,
                firm,
                1.0 - risk,
                1.0 - risk2,
                relative,
                local,
                sure,
                trust,
                longest,
                near,
                q,
                energy,
            ]
        )
    return np.asarray(dest, "f").reshape(-1, len(signals))


def v16buffer(current, future, width):
    rule = Notices()
    for r in reversed(future):
        rule.apply(r["resolved"], width)
    reverse = rule.apply(current["resolved"], width)["linked"]
    forward = current["tracked"]
    return forward + [
        current["resolved"][j] for j in reverse if current["resolved"][j] not in forward
    ]
