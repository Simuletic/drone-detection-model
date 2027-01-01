# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal multi-model daylight camera with fixture screening. Each stream has its own state."""

from pathlib import Path

from .aircam13 import ROOT
from .aircam13 import Monitor as V13
from .enhance4 import sha
from .fixture14 import Inspect
from .gate15 import Observe


class Monitor(V13):
    def __init__(
        self,
        config,
        device="auto",
        root=ROOT,
        verify=True,
        selected=None,
        reference=False,
    ):
        self.routes = {
            k: p
            for k, p in config["profiles15"].items()
            if not selected or k in selected
        }
        if not self.routes:
            raise ValueError("Missing daylight profile")
        paths = []
        for e in config["support14"]:
            f = Path(root) / e["file"]
            if verify and sha(f) != e["sha"]:
                raise ValueError("Fixture weight checksum mismatch")
            paths.append(f)
        self.inspect = Inspect(paths)
        super().__init__(config, device, root, verify, ["outdoor"], reference)

    def reset(self):
        super().reset()
        self.observer = Observe()
