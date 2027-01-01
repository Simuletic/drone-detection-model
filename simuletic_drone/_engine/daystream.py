# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal multi-camera building blocks. Create one StreamSet per source. Only pixels go to inference."""

from pathlib import Path

from .airborne import select
from .daylight import (
    ROOT,
    Detect,
    Layer,
    Quality,
    Stream,
    project,
    read,
    sha,
)
from .daylight import Camera as BaseCamera
from .fixedcam import Fixed
from .motionfusion import Signals


class Vote:
    def __init__(self, p):
        self.engine = Stream(p["steps"])
        self.filter = Quality(p["quality"]) if p.get("quality") else None

    def frame(self, im, obs, still):
        p = self.engine.process(im, obs, still=still)
        if self.filter:
            p = self.filter.apply(im, p, still)
        return p


class Combine:
    def __init__(self, profiles, variants, full):
        self.profiles = profiles
        self.variants = variants
        self.full = full
        self.reset()

    def reset(self):
        self.voters = {
            name: Vote(spec)
            for name, spec in self.profiles.items()
            if self.full or name in ("recall", "strict")
        }
        self.fixed = Fixed()
        self.signals = {v["source"]: Signals() for v in self.variants.values()}

    def frame(self, im, obs, still=False):
        out = {k: v.frame(im, obs, still) for k, v in self.voters.items()}
        rgb = obs["b"][:8] + obs["c"][:8] + obs["5"][:8]
        cached = {}
        if not still:
            self.fixed.update(im)
        for k, spec in self.variants.items():
            if still:
                cut = self.profiles["recall"]["threshold"]
                out[k] = [
                    [
                        s * (1.0 - cut) / max(1e-05, s * (1.0 - cut) + (1.0 - s) * cut),
                        x,
                        y,
                        w,
                        h,
                    ]
                    for s, x, y, w, h in out["recall"]
                ]
            else:
                key = spec["source"]
                if key not in cached:
                    cached[key] = self.signals[key].update(
                        im, out["recall"], out["strict"], rgb, obs["objects"], obs[key]
                    )
                values = cached[key]
                out[k] = self.fixed.apply(
                    select(values, spec["params"]), spec.get("fixed", 0)
                )
        return out


class StreamSet:
    def __init__(
        self, config, device="auto", root=ROOT, verify=True, full=False, selected=None
    ):
        self.cfg = config
        cam = BaseCamera("recall", root, device, config, verify)
        self.nets = cam.nets
        self.device = cam.device
        self.variants = {
            k: r for k, r in config["variants"].items() if not selected or k in selected
        }
        self.core = Combine(config["profiles"], self.variants, full)
        self.extras = {spec["source"] for spec in self.variants.values()}
        for k in sorted(self.extras):
            info = config["models"][k]
            path = Path(root) / info["folder"]
            if verify:
                for fn, h in info["hashes"].items():
                    if sha(path / fn) != h:
                        raise ValueError(
                            "Weight or configuration failed its integrity check for "
                            + k
                        )
            if info["mode"] == "stack":
                from .stacknet import loadnet

                self.nets[k] = loadnet(path / "model.safetensors", self.device)
            elif info["mode"] == "temporal":
                self.nets[k] = Detect(path, self.device)
            else:
                raise ValueError("Invalid motion source")
        self.reset()

    def reset(self):
        self.core.reset()
        self.layers = {}
        for k in self.extras:
            info = self.cfg["models"][k]
            if info["mode"] == "stack":
                from .stacknet import StackMemory

                self.layers[k] = StackMemory(info["size"])
            else:
                self.layers[k] = Layer(info["size"])

    def observations(self, images, still=False):
        out = {}
        for k, net in self.nets.items():
            r = self.cfg["models"][k]
            sz = r["size"]
            if k == "objects":
                out[k] = net.spot(images, sz)
            elif k not in self.extras:
                out[k] = net.run(images, sz, "full", limit=4 if sz > 640 else 8)
            elif still:
                out[k] = [[] for _ in images]
            elif r["mode"] == "stack":
                from .stacknet import infer

                layer = self.layers[k]
                b = []
                ready = []
                for im in images:
                    current = layer.input(im)
                    if b and (len(b) >= 6 or current[0].shape != b[-1][0].shape):
                        ready += infer(net, b, self.device)
                        b = []
                    b.append(current)
                if b:
                    ready += infer(net, b, self.device)
                out[k] = ready
            else:
                x, dims = zip(*[self.layers[k].advance(im) for im in images])
                out[k] = [project(o, d, sz) for o, d in zip(net.forward(x), dims)]
        return [{k: a[j] for k, a in out.items()} for j in range(len(images))]


__all__ = ["Detect", "ROOT", "read", "sha"]
