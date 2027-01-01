# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Re-score current boxes with observable local context and past support. No detection is replayed."""

import numpy as np

from .decision import Evidence, decide
from .union import agrees


def sat(x):
    return np.clip(x, 0.0, 1.0)


def response(x, c):
    if not len(x):
        return np.empty(0, dtype=np.float32)
    if c.get("mode") == "decision":
        return decide(x, c)
    (
        s,
        u,
        v,
        w,
        h,
        t,
        sky,
        smooth,
        active,
        moving,
        flat,
        clutter,
        prior,
        quiet,
        valid,
        count,
    ) = x.T
    hist = sat((prior - 0.05) / 0.31)
    support = sat(0.75 * hist + 0.37 * count)
    big = sat((s - 0.78) / 0.18)
    sky = sat((sky - 0.14) / 0.79)
    if c.get("mode") == "open":
        quality = sat((sky - 0.12) / 0.77)
        support = sat(0.67 * hist + 0.47 * count)
        threshold = c.get("minsupport", 0.64)
        up = sat((support - threshold) / max(0.1, 1 - threshold))
        level = np.log(np.maximum(1e-05, s)) - np.log(np.maximum(1e-05, 1.0 - s))
        level += valid * (c.get("repeat", 1.7) * up - 3.85 * (1.0 - support))
        level -= (
            c.get("unmoved", 0.78)
            * valid
            * (1.0 - moving)
            * (0.33 + 0.67 * quiet)
            * sat((0.82 - s) / 0.42)
        )
        level -= valid * clutter
        level += c.get("boost", 0.0)
        level -= c.get("wall", 4.45) * (1.0 - quality)
        weight = quality ** c.get("shape", 0.8)
        return np.round(sat(weight / (1.0 + np.exp(-level.clip(-22, 18)))), 7)
    static = (1 - moving) * (0.33 + 0.67 * quiet)
    credible = 1.0 - sat((s - 0.65) / 0.25)
    level = np.log(np.maximum(1e-05, s)) - np.log(np.maximum(1e-05, 1.0 - s))
    gain = (
        c.get("across", 0.0)
        * support
        * (0.17 + 0.54 * active + 0.32 * sky + 0.18 * moving)
    )
    gain += c.get("motion", 0.0) * active * (0.38 + 0.62 * support)
    gain += (
        c.get("residual", 0.0)
        * np.sqrt(t)
        * (0.15 + 0.85 * active)
        * (0.48 + 0.52 * support)
    )
    gain -= (
        c.get("idle", 0.0)
        * credible
        * (static + 0.8 * quiet * (1.0 - active) * (0.25 + 0.75 * (1.0 - sky)))
    )
    gain -= c.get("transient", 0.0) * (1 - support) * (1.0 - big) * (0.45 + 0.55 * sky)
    gain -= c.get("clutter", 0.0) * clutter * (1 - 0.65 * support)
    weight = c.get("sky", 0.0) * sky
    if c.get("contextual", False):
        weight *= 0.05 + 0.95 * support
    level += valid * gain + weight
    if c.get("bias", False):
        level += c["bias"] * valid
    s0 = 1.0 / (1.0 + np.exp(-level.clip(-24, 17)))
    if c.get("confirm", False):
        peak = np.maximum(t * active, s)
        gate = valid * sat((0.88 - peak) / 0.11) * sat((0.52 - support) / 0.22)
        s0 *= 1.0 - 0.95 * gate
    if c.get("rescue", 0.0):
        obj = (
            t
            * (0.22 + 0.78 * active)
            * (0.17 + 0.83 * sky)
            * (0.15 + 0.85 * support)
            * (1.0 - 0.8 * clutter)
        )
        s0 = np.maximum(s0, obj * c["rescue"])
    if c.get("shift", 0.0):
        s0 *= c["shift"]
    return np.round(sat(s0), 7)


def calibrate(scores, c):
    if not c.get("at"):
        return scores
    cut = c["at"]
    num = scores * (1 - cut)
    return np.round(num / np.maximum(1e-06, num + (1 - scores) * cut), 7)


def output(x, c, objects=None):
    if not len(x):
        return []
    a = np.asarray(x, dtype="float32")
    score = response(a, c)
    if c.get("check"):
        from .landcheck import modify, overlap_score

        if objects is None:
            raise ValueError("This profile requires general object detections")
        agreement = np.asarray(
            [overlap_score(v[1:5].tolist(), objects) for v in a], np.float32
        )
        score = modify(score, agreement, c["check"])
    score = calibrate(score, c)
    return sorted(np.column_stack([score, a[:, 1:5]]).tolist(), reverse=True)


def join(sets, limit=24):
    if len(sets) == 1:
        return sets[0]
    bs = sorted([row for a in sets for row in a], reverse=True)
    out = []
    for b in bs:
        if any((agrees(d, b) for d in out)):
            continue
        out.append(b)
        if len(out) == limit:
            break
    return out


class Stream:
    def __init__(self, recipe):
        self.recipe = recipe
        self.steps = [Evidence() for r in recipe]

    def process(self, im, predict, still=False):
        out = []
        for i, (r, step) in enumerate(zip(self.recipe, self.steps)):
            step.local = self.steps[0].local
            m = [predict[k][:9] for k in r["base"]]
            aux = predict[r["aux"]][:9] if r.get("aux") and (not still) else []
            x = step.build(im, m, aux, r, still, i == 0)
            out.append(output(x, r["rule"], predict.get("objects")))
        return join(out)
