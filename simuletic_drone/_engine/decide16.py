# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Replay the frozen models without decoding or evaluating the same image twice."""

import numpy as np

from . import fusion16 as fuse
from .signals16 import Trace

BASELINES = ("v9", "v15", "union")
PROFILES = BASELINES + ("v16", "recall", "guard", "neural")


def evaluate(x, ix, m, jx, tracks, policy15, policies, verifier=None, names=PROFILES):
    """Yield {profile: (rectangles, attribution)} per image. Accepts no labels."""
    main, a, b, veto = fuse.build(x, ix, m, jx, tracks, policy15, verifier)
    ranks = {}
    for key in names:
        if key in BASELINES:
            continue
        model = policies[key]
        if model["verifier"] and verifier is None:
            raise ValueError(f"{key} needs {model['verifier']}")
        ranks[key] = fuse.proposal(a, b, veto, model["config"])
    for i, old in enumerate(main):
        sl = slice(ix[i], ix[i + 1])
        wl = slice(jx[i], jx[i + 1])
        result = {}
        if "v15" in names:
            result["v15"] = (old, ["v15"] * len(old))
        if "v9" in names or "union" in names:
            nine = fuse.boxes(x[sl], 6)
            if "v9" in names:
                result["v9"] = (sorted(nine, reverse=True), ["v9"] * len(nine))
            if "union" in names:
                result["union"] = fuse.priority(old, [(box, "v9") for box in nine])
        for key, (fast, slow) in ranks.items():
            boxes, via = fuse.append_frame(old, x[sl], fast[sl], m[wl], slow[wl])
            if boxes[: len(old)] != old:
                raise RuntimeError("An existing detection was changed")
            result[key] = (boxes, via)
        yield result


class Combine:
    """No recurrent state shared across cameras. Feed observations in timestamp order."""

    def __init__(self, base, policy, selected=("v16",), verifier=None):
        self.base = base
        self.policy = policy
        self.selected = tuple(selected)
        self.verifier = verifier
        if not self.selected or set(self.selected).difference(PROFILES):
            raise ValueError(f"Choose one or more of {PROFILES}")
        self.reset()

    def reset(self):
        self.trace = Trace()

    def apply(self, observations, still=False):
        if not observations:
            return []
        short, wide, tracks = ([], [], [])
        for record in observations:
            if still:
                self.reset()
            short.append(record["_short"])
            wide.append(record["_wide"])
            tracks.append(self.trace.advance(wide[-1]))
        if still:
            self.reset()
        self.current_tracks = tracks
        ix = np.cumsum([0] + [len(x) for x in short])
        jx = np.cumsum([0] + [len(x) for x in wide])
        return list(
            evaluate(
                np.concatenate(short),
                ix,
                np.concatenate(wide),
                jx,
                np.concatenate(tracks),
                self.base,
                self.policy,
                self.verifier,
                self.selected,
            )
        )
