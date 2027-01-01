# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
import os
from pathlib import Path

from .landmarks import Ground
from .policy import Stream
from .predict import Detect, read, sha, torch
from .reliability import Quality
from .residual import Layer, project

ROOT = Path(__file__).resolve().parent


def needed(steps):
    keys = set("".join((rec["base"] + rec.get("aux", "") for rec in steps)))
    if any((rec["rule"].get("check") for rec in steps)):
        keys.add("objects")
    return sorted(keys)


class Camera:
    """One mutable state per camera. Use reset() on any source or field-of-view change."""

    def __init__(self, profile, root=ROOT, device="auto", config=None, verify=True):
        self.root = Path(root)
        if config is None:
            config = read(self.root / "daylight.json")
        self.p = config["profiles"][profile]
        self.profile = profile
        self.steps = self.p["steps"]
        self.cut = self.p["threshold"]
        self.info = config["models"]
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device not in ["cpu", "cuda"]:
            raise ValueError(device)
        self.device = device
        if device == "cuda":
            torch.set_float32_matmul_precision("high")
        torch.set_num_threads(min(5, os.cpu_count() or 2))
        self.keys = needed(self.steps)
        self.nets = {}
        loaded = {}
        for k in self.keys:
            r = self.info[k]
            path = self.root / r["folder"]
            if verify:
                for name, digest in r["hashes"].items():
                    if sha(path / name) != digest:
                        raise ValueError(
                            "Weight or configuration failed its integrity check for "
                            + k
                        )
            cls = Ground if k == "objects" else Detect
            if (path, cls) not in loaded:
                loaded[path, cls] = cls(path, device)
            self.nets[k] = loaded[path, cls]
        self.reset()

    def reset(self):
        self.engine = Stream(self.steps)
        self.filter = Quality(self.p["quality"]) if self.p.get("quality") else None
        self.layers = {
            k: Layer(self.info[k]["size"])
            for k in self.keys
            if self.info[k]["mode"] == "temporal"
        }


__all__ = ["Detect", "Layer", "Quality", "Stream", "project", "read", "sha", "torch"]
