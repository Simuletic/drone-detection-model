# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal appearance and track evidence for additional proposals only.
Box positions are used to compare neighbouring frames and sample the local
background. Absolute image coordinates, site names and labels are not inputs.
"""

from collections import deque

import numpy as np


def clip(a):
    return np.clip(a, 0.0, 1.0)


class Trace:
    def __init__(self):
        self.past = deque(maxlen=6)

    def advance(self, current):
        result = np.zeros((len(current), 8), float)
        if len(current):
            centre = current[:, :2]
            side = np.maximum(5.0, current[:, 2:4])
            scale = np.maximum(11.0, side.max(1))
            for gap, prev in enumerate(reversed(self.past), 1):
                if not len(prev):
                    continue
                delta = centre[:, None] - prev[None, :, :2]
                shift = np.sqrt(np.sum(delta**2, axis=2))
                shape = np.max(
                    np.abs(np.log(np.maximum(5.0, prev[None, :, 2:4]) / side[:, None])),
                    2,
                )
                compat = clip(1.48 - shape * 1.54)
                dist = shift / (gap * (14.0 + scale[:, None]))
                match = clip(1.17 - dist * 0.54) * compat
                score = np.max(prev[:, 4:6], 1)
                conf = match * np.sqrt(score)
                nearest = np.argmax(conf, axis=1)
                row = np.arange(len(current))
                rel = conf[row, nearest]
                movement = shift[row, nearest]
                flight = clip((movement - 1.3 - 0.038 * scale) / (1.3 + 0.24 * scale))
                steady = clip(1.3 - movement / (1.5 + 0.11 * scale))
                result[:, 0] = np.maximum(result[:, 0], rel)
                result[:, 1] = np.maximum(result[:, 1], rel * flight)
                result[:, 2] += rel
                result[:, 3] += rel * flight
                result[:, 4] += rel * steady
                result[:, 5] = np.maximum(result[:, 5], rel * steady)
                if gap == 1:
                    result[:, 6] = rel
                    result[:, 7] = rel * flight
        self.past.append(current[:, :6].copy())
        return result


def summarize(wide, tracks):
    (
        x,
        y,
        w,
        h,
        multi,
        fine,
        sky,
        water,
        road,
        wall,
        trees,
        bird,
        soft,
        rim,
        surrounding,
        field,
        cover,
        age,
        level,
        ring,
        local,
        dark,
        light,
        area,
        border,
        outer,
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
        length,
        mass,
        span,
        extension,
        near,
        far,
        leaf,
        trunk,
        body,
        spread,
        back,
        line,
        outside,
        plain,
        edges,
        saturation,
        intensity,
        dark2,
        light2,
        tight,
        loose,
        repeated,
        match,
        day,
    ) = wide.T
    best = np.maximum(multi, fine)
    size = np.maximum(w, h)
    change = np.maximum.reduce([c, k, f])
    diff = np.maximum.reduce([a, d, g])
    movement = clip(np.maximum((change - 0.035) * 2.95, (diff - 0.17) * 1.98))
    anchored = clip((0.55 - diff) * 2.6) * clip((0.24 - change) * 6.0) * clip(age)
    place = np.maximum.reduce([sky, soft * 0.71 + surrounding * 0.29])
    clutter = np.maximum(wall, trees)
    link, displaced, support, travel, fixed, exact, last, recent = tracks.T
    dense = np.maximum(near, far)
    shadow = np.maximum(dark, dark2)
    bright = np.maximum(light, light2)
    contrast = np.maximum(shadow, bright)
    features = [
        np.log1p(size) * 0.23,
        np.log((w + 2) / (h + 2)) * 0.7,
        multi,
        fine,
        day,
        match,
        np.minimum(best, day),
        np.sqrt(multi * fine),
        np.log(0.01 + best) * 0.35,
        np.log(0.025 + day) * 0.35,
        sky,
        water,
        road,
        wall,
        trees,
        bird,
        soft,
        surrounding,
        field,
        clip(age),
        clip(age / 7.0),
        level / 255.0,
        ring / 60.0,
        local / 60.0,
        shadow / 95.0,
        bright / 95.0,
        (shadow - bright) / (12.0 + contrast),
        area,
        border,
        outer,
        power / 65.0,
        a,
        b,
        c,
        d,
        e,
        f,
        g,
        j,
        k,
        change,
        diff,
        movement,
        anchored,
        length,
        mass,
        np.log1p(span) * 0.57,
        extension,
        dense,
        leaf,
        trunk,
        body,
        spread / 45.0,
        back / 45.0,
        line,
        outside,
        plain,
        edges,
        saturation,
        intensity / 60.0,
        contrast / (ring + 9.0) * 0.25,
        contrast / (power + 8.0) * 0.25,
        np.log1p(tight) * 0.48,
        np.log1p(loose) * 0.45,
        np.log1p(repeated) * 0.5,
        loose / (age + 2.0),
        tight / (age + 2.0),
        (loose - tight) / (loose + 1.0),
        link,
        displaced,
        clip(support / 4.0),
        clip(travel / 3.0),
        clip(fixed / 3.0),
        exact,
        last,
        recent,
        anchored * exact,
        movement * displaced,
        best * movement,
        place * (1.0 - clutter),
        clutter * movement,
        clip(body * 8.0) * movement,
    ]
    return np.clip(np.column_stack(features), -3.0, 3.0)


def predict(x, weights):
    if not len(x):
        return np.empty(0)
    z = np.clip((x - weights["offset"]) / weights["scale"], -4.0, 4.0)
    pred = []
    for model in weights["layers"]:
        v = z[:, model["cols"]]
        for j, (a, b) in enumerate(model["net"]):
            v = v @ np.asarray(a) + b
            if j < len(model["net"]) - 1:
                v = np.maximum(0.0, v)
        pred.append(v[:, 0])
    logits = np.mean(pred, axis=0)
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -25.0, 25.0)))
