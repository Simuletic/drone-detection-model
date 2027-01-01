# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal detector with a second look at small objects on the original camera grid."""

from pathlib import Path

import numpy as np

from . import patchhead
from .anchor4 import Evidence
from .choice4 import apply
from .native4 import Native
from .recurring4 import Recurrence
from .skystream import ROOT, DayStreams, read, sha


class Refinement:
    def __init__(self, config, device, root=ROOT, verify=True, selected=None):
        self.device = device
        self.rules = {
            k: p
            for k, p in config["enhancements"].items()
            if not selected or k in selected
        }
        if not self.rules:
            raise ValueError("Missing research profile")
        self.nets = []
        if any((s["mode"] >= 0 for s in self.rules.values())):
            for name in ("simple", "quality", "motion", "patches"):
                spec = config["native"][name]
                p = Path(root) / spec["file"]
                if verify and sha(p) != spec["sha"]:
                    raise ValueError("Invalid native classifier " + name)
                self.nets.append(patchhead.load(p, spec["mode"], device))
        self.reset()

    def reset(self):
        self.extractor = Native()
        self.evidence = Evidence()
        self.mem = Recurrence()

    def components(self, images, still):
        if not self.nets or still:
            return [([], []) for _ in images]
        rows = []
        tiles = []
        ix = [0]
        for im in images:
            x, v = self.extractor.observe(im)
            rows.extend(x)
            tiles.extend(v)
            ix.append(len(rows))
        z = np.stack(
            [patchhead.score(m, rows, tiles, self.device) for m in self.nets], axis=-1
        )
        return [(rows[a:b], z[a:b]) for a, b in zip(ix[:-1], ix[1:])]

    def advance(self, im, result, objects, component):
        x, y = component
        a, b = self.evidence.observe(im, result["day"], result["sparse"], objects, x, y)
        self.mem.update(im)
        return {
            k: self.mem.filter(apply(a, b, p), p.get("recurring", 0.0))
            for k, p in self.rules.items()
        }


class Enhanced:
    def __init__(self, config, device="auto", root=ROOT, verify=True, selected=None):
        self.base = DayStreams(config, device, root, verify, selected=["day", "sparse"])
        self.device = self.base.device
        self.refine = Refinement(config, self.device, root, verify, selected)
        self.reset()

    def reset(self):
        self.base.reset()
        self.refine.reset()


__all__ = ["ROOT", "read", "sha"]
