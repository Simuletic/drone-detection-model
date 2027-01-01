# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Conservative fixture rejection after detection. Do not equate an intersecting edge with an attached object."""

import numpy as np

from .surveil14 import Observe, assemble, sat, select


def encode(z):
    (
        x,
        y,
        w,
        h,
        core,
        early,
        multi,
        sc,
        se,
        sm,
        af,
        az,
        ag,
        am,
        bf,
        bz,
        bg,
        bm,
        cf,
        cz,
        cg,
        cm,
        ridge,
        line,
        span,
        power,
        outer,
        rec,
        tight,
        age,
        strength,
        dark,
        white,
        level,
        j,
        k,
    ) = z.T
    confidence = (j + k) * 0.5
    net = np.minimum(j, k)
    post = sat(0.41 * line + 0.54 * ridge + 0.05 * span)
    norm0 = 0.64 * af + 0.36 * ag
    norm1 = 0.61 * bf + 0.39 * bg
    norm2 = 0.68 * cf + 0.32 * cg
    agreement = np.minimum(norm0, np.maximum(norm1, norm2))
    center = np.minimum(az, np.maximum(bz, cz))
    stable = np.maximum(
        agreement * 0.89 + 0.11 * center, center * 0.73 + 0.27 * agreement
    )
    slow = np.minimum(af, np.maximum(bf, cf))
    consistent = sat(0.8 * stable + 0.2 * slow)
    obvious = (
        sat((0.65 - norm0) * 1.95)
        * sat(age)
        * sat((0.75 - np.minimum(norm1, norm2)) * 1.6)
    )
    shape = sat((np.maximum(dark, white) - 8.0) * 0.047)
    size = np.maximum(w, h)
    texture = sat((outer - 2.0) / (strength * 0.47 + 6.0))
    contrast = np.maximum(dark, white)
    recurring = tight / np.maximum(1.0, np.minimum(age, 28))
    pressed = sat(0.63 * texture + 0.54 * post)
    crisp = sat(0.9 * texture + 0.56 * post + 0.24 * sat((14.0 - contrast) * 0.092))
    ghost = sat((16.0 - contrast) * 0.076) * sat((27.0 - size) * 0.072)
    glint = sat((white - dark + 4.0) * 0.044) * sat((25.0 - size) * 0.061)
    darkside = sat((dark - white + 6.0) * 0.048)
    return np.column_stack(
        [
            core,
            early,
            multi,
            sc,
            se,
            sm,
            confidence,
            net,
            post,
            stable,
            center,
            consistent,
            obvious,
            shape,
            size,
            texture,
            contrast,
            recurring,
            pressed,
            crisp,
            ghost,
            glint,
            darkside,
            tight,
            age,
            norm0,
            norm1,
        ]
    )


def decision(z, p):
    (
        core,
        early,
        multi,
        sc,
        se,
        sm,
        confidence,
        net,
        post,
        stable,
        center,
        consistent,
        obvious,
        shape,
        size,
        texture,
        contrast,
        recurring,
        pressed,
        crisp,
        ghost,
        glint,
        darkside,
        tight,
        age,
        norm0,
        norm1,
    ) = z.T
    pole = (
        (confidence > p["logit"])
        & (post > p["post"])
        & (net > p["agree"])
        & (obvious < p["motion"])
    )
    anchored = (consistent > p["similar"]) & ((center > p["raw"]) | (tight >= 1))
    lamp = anchored & (post > p["spine"]) & (confidence > p["lower"])
    connected = (
        (stable > p["patch"])
        & (center > p["location"])
        & (pressed > p["edge"])
        & (tight >= p["history"])
        & (confidence > p["floor"])
    )
    wall = (
        (stable > p["wall"])
        & (texture > p["busy"])
        & (center > p["same"])
        & (tight >= p["visits"])
        & (recurring > p["rate"])
    )
    faint = (
        (age >= 1)
        & (tight >= 1)
        & (consistent > p["still"])
        & ((ghost > p["grey"]) | (glint > p["light"]) & (texture > 0.43))
    )
    veto = pole | lamp | connected | wall | faint
    raw = core.copy()
    if p.get("both", 0.0):
        supported = (
            (sm >= p["both"])
            & (se >= p["pair"])
            & (size >= p["size"])
            & (darkside >= p["shade"])
            & (obvious > p["travel"])
            & (texture > p["rough"])
        )
        raw = np.maximum(raw, np.where(supported, early * 0.96, 0.0))
    return np.where(veto, 0.0, raw)


def ranks(z, profiles):
    x = encode(z)

    def ablated():
        t = z.copy()
        t[:, 34:] = -25.0
        return encode(t)

    return {
        k: decision(ablated() if p.get("ablation") else x, p)
        for k, p in profiles.items()
    }


def classify(z, profiles):
    return {k: select(z, s) for k, s in ranks(z, profiles).items()}


__all__ = ["Observe", "assemble", "select"]
