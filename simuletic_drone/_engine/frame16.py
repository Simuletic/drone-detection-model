# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Record the two sets of camera observations needed by the fusion stage.

The short list is identical to v15. The wide list retains weaker v9 and detail
proposals, their native patch and motion measurements, and support from v3.
A fresh Field view is captured per input even inside a batched forward pass.
"""

from copy import copy
from pathlib import Path

import numpy as np

from .aircam13 import ROOT, Stream, read
from .aircam13 import Monitor as Parent
from .aircam15 import Monitor as Previous
from .dual13 import classify as legacy_score
from .dual13 import scores
from .gate15 import Observe, assemble, classify


class Features(Stream):
    def advance(self, im, z, baseline, day):
        result = self.v9.advance(im, z, baseline)
        m = self.history.feed(im, self.v9.field, result)
        m = self.local.augment(im, m)
        result.update(legacy_score(m, day, self.config, self.settings))
        result["_wide"] = wide(m, [0, len(m)], [day])
        result["_field"] = copy(self.v9.field)
        return result


def wide(m, bounds, day):
    return np.column_stack([m, scores(m, bounds, day)])


def scene(grid, measurements, width, height):
    n = len(measurements)
    x = np.zeros((n, 18))
    x[:, :4] = measurements[:, :4]
    x[:, 15:17] = x[:, :2] / [width, height]
    x[:, 17] = x[:, 2] * 1280 / width
    return np.column_stack([measurements, grid.query(x)])


class Engine(Previous):
    def __init__(self, config=None, device="auto", root=ROOT, verify=True):
        if config is None:
            config = read(Path(root) / "daylight.json")
        super().__init__(config, device, root, verify, ["daytime"], False)

    def reset(self):
        super().reset()
        p = self.paths
        self.paths = Features(p.v9, p.settings, p.prior, p.previous, p.full, p.config)

    def observations(self, images, still=False):
        if not images:
            return []
        answers = Parent.predict_all(self, images, still)
        for im, rec in zip(images, answers, strict=True):
            if still:
                self.observer = Observe()
            p = assemble(rec["outdoor"], rec["day"], rec["multiscale"])
            features, patches = self.observer.feed(im, p)
            z = np.column_stack([features, self.inspect.inspect(patches)])
            rec.update(classify(z, self.routes))
            rec["_short"] = scene(rec.pop("_field"), z, im.shape[1], im.shape[0])
        if still:
            self.observer = Observe()
        return answers
