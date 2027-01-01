# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Sky candidate verifier. Optional profiles never add boxes or change locations."""

import numpy as np

from .notify16 import Notices


def descriptors(z, rank, probs):
    side, edge, detail, peak, texture, spread, offset = z.T
    resolved = np.minimum.reduce([edge, np.maximum(peak, 0.74 * spread), 5.0 * detail])
    relative = resolved / (texture + 8.0)
    edgeRatio = detail / (edge + 1.0)
    clip = lambda a: np.minimum(a, 1.0)

    def logit(u):
        return np.log((0.01 + u) / (1.01 - u))

    return np.column_stack(
        [
            logit(rank) / 4.6,
            clip(side / 14),
            clip(resolved / 70),
            clip(relative / 4.5),
            clip(edgeRatio / 0.34),
            clip(peak / 110),
            logit(probs[:, 0]) / 4.6,
            logit(probs[:, 1]) / 4.6,
            logit(probs[:, 2]) / 4.6,
        ]
    )


def evidence(matrix, weights):
    return matrix @ np.array(weights)


class SkyVerifier:
    def __init__(self, config, models):
        self.rules = config
        self.models = models
        self.reset()

    def reset(self):
        self.notice = Notices()

    def step(self, boxes, width, z, prob):
        selected = {k: [] for k in self.rules}
        if len(boxes):
            x = descriptors(np.asarray(z), np.asarray(boxes)[:, 0], np.asarray(prob))
            for k, config in self.rules.items():
                values = evidence(x, config["weights"])
                selected[k] = np.flatnonzero(values >= config["cut"]).tolist()
        air = selected["resolved"]
        signal = self.notice.apply([boxes[i] for i in air], width)
        selected["tracked"] = [air[i] for i in signal["linked"]]
        selected["moving-sky"] = [air[i] for i in signal["moving"]]
        selected["instant"] = sorted(
            set(selected["tracked"]) | set(selected["distinct"])
        )
        return selected

    def apply(self, image, boxes, stats=None):
        from .optic16 import scores, tile
        from .skywatch16 import measurements

        if stats is None:
            stats = [measurements(image, b) for b in boxes]
        tiles = [tile(image, b) for b in boxes]
        probs = np.asarray([scores(m, tiles) for m in self.models]).T
        return self.step(boxes, image.shape[1], stats, probs)
