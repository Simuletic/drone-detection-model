# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""V17 camera evidence and alert streams. State is private to one camera."""

import numpy as np
import torch
from safetensors.torch import load_file

from .net17 import SkyNet


def network(path):
    model = SkyNet(temporal=True, width=16)
    model.load_state_dict(load_file(str(path), device="cpu"))
    return model.eval()


@torch.inference_mode()
def classifier(model, x):
    if not len(x):
        return np.empty(0, np.float32)
    return (
        torch.cat([model(part) for part in torch.as_tensor(np.asarray(x)).split(128)])
        .detach()
        .numpy()
    )
