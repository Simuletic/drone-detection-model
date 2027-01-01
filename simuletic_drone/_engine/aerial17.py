# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Complement normalized patch features with measurements at the original pixel scale."""

import numpy as np

from .interact17 import expand
from .policy17 import clip, decide, features, with_history


def optical(f, optics):
    z = np.asarray(optics, "f").reshape(-1, 7)
    size, edge, fine, peak, texture, span, offset = z.T
    energy = np.minimum.reduce([edge, np.maximum(peak, span * 0.74), fine * 4.25])
    acutance = fine / (edge + 1.0)
    level = clip((energy - 5) / 25)
    core = clip((energy - 6) / (13 + texture * 0.74))
    rolloff = clip((acutance - 0.1) / 0.22)
    tip = clip((energy + fine * 3.0) / (32 + texture))
    edge_at_scale = clip(energy / (15 + 0.39 * size + 0.74 * texture))
    signal = np.sqrt(level * rolloff)
    appearance = rolloff * 0.35 + edge_at_scale * 0.65
    prior = np.maximum(f["motion"], f["past_high"])
    old = np.maximum(0.68 * f["stable"], prior)
    f.update(
        energy=energy,
        acutance=acutance,
        level=level,
        core=core,
        rolloff=rolloff,
        tip=tip,
        edge_at_scale=edge_at_scale,
        signal=signal,
        appearance=appearance,
        confirm=old,
        confirmed=prior * appearance,
        vivid=signal * f["rank"],
        solid=core * f["isolated"],
        highcut=clip(f["rank"] * 0.6 + rolloff * 0.64 - 0.3),
        streak=old * (0.25 + 0.75 * rolloff),
        local_peak=tip * f["local"],
        outline_path=appearance * f["stable"],
        past_signal=f["past_high"] * (0.45 + 0.55 * signal),
    )
    return f


def current(boxes, optics, props, nets, support, width, still=False):
    f = features(boxes, optics, props, nets)
    h = support.step(boxes, width, f, still)
    return optical(expand(with_history(f, h)), optics)


def apply(f, cfg):
    keep = decide(f, cfg)
    if "minimum" in cfg:
        keep &= f["energy"] >= cfg["minimum"]
    if "verification" in cfg:
        p = cfg["verification"]
        now = (
            (f["high"] >= p["rank"])
            & (f["energy"] >= p["strength"])
            & (f["isolated"] >= p["compact"])
        )
        continued = (f["confirm"] >= p["support"]) & (f["energy"] >= p["weak"])
        keep &= now | continued
    return keep
