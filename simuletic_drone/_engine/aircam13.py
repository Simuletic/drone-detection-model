# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal multi-scale daylight camera. Each state belongs to one camera and one shot."""

from .anchor10 import Memory
from .lookout9 import ROOT, Lookout, read
from .support11 import Support


class Stream:
    def __init__(self, parent, settings, prior, previous, full, config):
        self.config = config
        self.v9 = parent
        self.history = Memory()
        self.local = Support()
        self.settings = settings
        self.prior = prior
        self.full = full
        self.previous = previous


class Monitor(Lookout):
    def __init__(
        self,
        config,
        device="auto",
        root=ROOT,
        verify=True,
        selected=None,
        reference=False,
    ):
        self.policy13 = config
        self.cases = {
            k: v for k, v in config["outdoor"].items() if not selected or k in selected
        }
        if not self.cases:
            raise ValueError("Unknown profile")
        self.past = config["camera"]
        self.previous = config["sentry"]
        self.full12 = reference
        super().__init__(
            config, device, root, verify, ["multiscale", "detail"], reference
        )

    def reset(self):
        super().reset()
        self.paths = Stream(
            self.paths, self.cases, self.past, self.previous, self.full12, self.policy13
        )

    def predict_all(self, images, still=False, aux=None):
        if not images:
            return []
        if len(images) > 8:
            raise ValueError("Provide batches of at most 8 frames")
        if still:
            self.reset()
        obs = self.base.observations(images, still)
        proposals = self.refine.components(images, still)
        out = []
        for im, v, comp in zip(images, obs, proposals, strict=True):
            if still:
                self.reset()
            result = self.base.core.frame(im, v, still)
            result.update(self.base.fusion.advance(im, v, result["motion"]))
            result.update(self.refine.advance(im, result, v["objects"], comp))
            z = self.cues.observe(im, result, v["objects"])
            result.update(self.paths.advance(im, z, None, result["day"]))
            if aux is not None:
                aux.append(v["objects"])
            out.append(result)
        if still:
            self.reset()
        return out


__all__ = ["ROOT", "read"]
