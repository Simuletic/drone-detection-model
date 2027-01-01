# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Reduce agreement with high-confidence ground objects with very similar boxes."""


def overlap_score(pred, land):
    x, y, w, h = pred[-4:]
    maxq = 0.0
    for tag, s, u, v, r, t in land:
        if s < 0.31:
            continue
        if abs(x - u) > 0.53 * r + 0.08 * w or abs(y - v) > 0.53 * t + 0.08 * h:
            continue
        iw = max(0, min(w, r, (w + r) * 0.5 - abs(u - x)))
        ih = max(0, min(h, t, (h + t) * 0.5 - abs(v - y)))
        i = iw * ih
        f = i / max(r * t + w * h - i, 1e-06)
        if f < 0.11:
            continue
        q = min(1.0, (s - 0.31) / 0.36) * min(1.0, (f - 0.11) / 0.34)
        maxq = max(maxq, q)
    return maxq


def modify(score, measure, penalty):
    import numpy as np

    if not penalty:
        return score
    odds = np.exp(-measure * penalty)
    return np.round(score * odds / (1.0 - score + score * odds), 7)
