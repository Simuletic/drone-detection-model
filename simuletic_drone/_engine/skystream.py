# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Local daylight camera inference. Input is a chronological stream of BGR images."""

from pathlib import Path

from .daystream import ROOT, Combine, Detect, StreamSet, read, sha
from .fusion3 import Fusion


def fixed_forward(call):

    def invoke(ims):
        n = len(ims)
        if not n or n >= 8:
            return call(ims)
        return call(list(ims) + [ims[-1]] * (8 - n))[:n]

    return invoke


class DayStreams(StreamSet):
    def __init__(
        self, config, device="auto", root=ROOT, verify=True, full=False, selected=None
    ):
        self.rules = {
            k: p for k, p in config["fusion"].items() if not selected or k in selected
        }
        if not self.rules:
            raise ValueError("Missing daytime profile")
        variants = (
            config["variants"] if full else {"motion": config["variants"]["motion"]}
        )
        warm = dict(variants)
        if any((p["high"] for p in self.rules.values())):
            warm["secondary"] = {"source": "high"}
        cfg = {**config, "variants": warm}
        super().__init__(cfg, device, root, verify, full)
        self.core = Combine(config["profiles"], variants, full)
        self.variants = variants
        self.root = Path(root)
        self.view = config
        weights = {}
        for k in set((n for p in self.rules.values() for n in p["weights"])):
            spec = config["rankers"][k]
            path = self.root / spec["file"]
            if verify and sha(path) != spec["sha"]:
                raise ValueError("Invalid proposal weights for " + k)
            weights[k] = read(path)
        self.fusion = Fusion(self.rules, weights)
        self.previous = config.get("historic", {}) if full else {}
        for k in {p["source"] for p in self.previous.values()}:
            meta = cfg["models"][k]
            rootpath = self.root / meta["folder"]
            if verify and any(
                (sha(rootpath / f) != d for f, d in meta["hashes"].items())
            ):
                raise ValueError("Historic checkpoint changed")
            self.nets[k] = Detect(rootpath, self.device)
        if self.device == "cuda":
            for net in self.nets.values():
                if isinstance(net, Detect):
                    net.forward = fixed_forward(net.forward)
        self.reset()

    def reset(self):
        super().reset()
        if hasattr(self, "fusion"):
            self.fusion.reset()


__all__ = ["ROOT", "read", "sha"]
