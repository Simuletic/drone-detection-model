# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Airspace-aware stream inference. The caller must reset the camera when the view changes."""

from pathlib import Path

from .enhance4 import ROOT, Enhanced, read, sha
from .sentinel9 import Panel
from .skytrace5 import Observer
from .skyview7 import Regions
from .small8 import model as small_net


class Lookout(Enhanced):
    def __init__(
        self,
        config,
        device="auto",
        root=ROOT,
        verify=True,
        selected=None,
        reference=False,
    ):
        self.settings = {
            k: v for k, v in config["survey"].items() if not selected or k in selected
        }
        if not self.settings:
            raise ValueError("Missing scene profile")
        self.reference = {}
        self.policy6 = config["policy6"]
        self.baseline6 = config["flight"]
        self.scene_net = None
        self.priorOptions = config["refined"]
        self.regionalOptions = config["regional"]
        self.microNets = []
        for item in config["tiny"]:
            path = Path(root) / item["file"]
            if verify and sha(path) != item["sha"]:
                raise ValueError("Tiny verifier checksum mismatch")
            self.microNets.append(small_net(path, item["joint"], "cpu"))
        self.nets6 = []
        for item in config["verifiers"]:
            path = Path(root) / item["file"]
            if verify and sha(path) != item["sha"]:
                raise ValueError("Motion verifier checksum mismatch")
            self.nets6.append(read(path))
        self.options = ["noAlign", "open"]
        super().__init__(config, device, root, verify, self.options)
        spec = config["semantic"]
        modeldir = Path(root) / spec["folder"]
        if verify:
            for file, digest in spec["hashes"].items():
                if sha(modeldir / file) != digest:
                    raise ValueError("Incorrect scene model " + file)
        self.scene_net = Regions(modeldir, self.device)
        self.reset()

    def reset(self):
        super().reset()
        self.cues = Observer()
        self.paths = Panel(
            self.nets6,
            self.policy6,
            self.baseline6,
            self.regionalOptions,
            self.settings,
            self.scene_net,
            self.microNets,
        )
        self.paths.priors = self.priorOptions


__all__ = ["ROOT", "read"]
