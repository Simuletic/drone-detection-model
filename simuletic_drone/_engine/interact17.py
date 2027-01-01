# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Support must be accompanied by image evidence. Use the same rule for every camera."""

import numpy as np


def expand(f):
    m = np.minimum
    M = np.maximum
    contour = np.sqrt(f["isolated"] * (f["detail"] * 0.5 + f["focus"] * 0.5))
    angular = f["aspect"] * f["bright"]
    recent = M(f["stable"], f["persistence"] * 0.93)
    energy = M(f["high"], contour)
    f.update(
        contour=contour,
        objectness=angular,
        contrast_motion=f["motion"] * contour,
        sharp_path=contour * recent,
        rank_path=recent * (0.17 + 0.83 * f["rank"]),
        compact_path=recent * (0.14 + 0.86 * f["isolated"]),
        pinned=f["past_high"] * M(f["isolated"], f["rank"]),
        follows=f["past_high"] * recent,
        strong_shape=M(f["high"], angular),
        continuity=M(f["stable"] * f["isolated"], f["past_high"] * f["rank"]),
        shift=f["motion"] * f["delta"],
        registered=recent * 0.5 * (f["prior"] + f["bright"]),
        context=f["detail"] * (0.5 * f["shape"] + 0.5 * f["aspect"]),
        supported=recent * energy,
        resolved=M(f["high"] * 0.96, f["isolated"] * f["rank"]),
    )
    return f
