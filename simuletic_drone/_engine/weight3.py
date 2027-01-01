# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Frozen ranker. Lower scores are not probabilities. Only small dense layers, no executable checkpoints."""

import numpy as np

from .proposal3 import features


def scores(data, w):
    if not len(data):
        return np.empty(0)
    x = features(data)
    v = []
    for p in w:
        z = x[:, np.asarray(p["cols"], np.int32)]
        z = np.clip(
            (z - np.asarray(p["center"], "float32"))
            * np.asarray(p["scale"], "float32"),
            -5.0,
            5.0,
        )
        for i, node in enumerate(p["layers"]):
            mat = np.asarray(node[0], "float32")
            z = z @ mat + np.asarray(node[1], "float32")
            if i < len(p["layers"]) - 1:
                z = np.maximum(z, 0.0)
        v.append(np.ravel(z))
    return np.round(np.mean(v, axis=0), 5)


def attach(w):
    return [
        {
            **p,
            "layers": [
                [np.asarray(x, "float32"), np.asarray(y, "float32")]
                for x, y in p["layers"]
            ],
        }
        for p in w
    ]
