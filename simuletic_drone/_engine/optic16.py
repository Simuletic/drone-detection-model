# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Tiny appearance verifier. Applied only to existing v16 proposals."""

import cv2
import numpy as np
import torch
from torch import nn


def tile(image, b):
    x, y, w, h = b[-4:]
    size = max(8.0, max(w, h) * 2.12)
    height, width = image.shape[:2]
    side = min(768, round(size))
    x0 = max(0, round(x) - side // 2)
    y0 = max(0, round(y) - side // 2)
    x1 = min(width, round(x) + side - side // 2)
    y1 = min(height, round(y) + side - side // 2)
    part = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    if x1 - x0 < side or y1 - y0 < side:
        a = max(0, side // 2 - round(x))
        c = max(0, side // 2 - round(y))
        part = cv2.copyMakeBorder(
            part,
            c,
            side - part.shape[0] - c,
            a,
            side - part.shape[1] - a,
            cv2.BORDER_REPLICATE,
        )
    return cv2.resize(
        part, (32, 32), interpolation=cv2.INTER_AREA if side > 32 else cv2.INTER_CUBIC
    )


def channels(x):
    y = x.float()
    core = y - y.mean(dim=(2, 3), keepdim=True)
    var = core.square().mean(dim=(2, 3), keepdim=True)
    high = y - nn.functional.avg_pool2d(y, 5, 1, padding=2, count_include_pad=False)
    return torch.cat(
        (core / torch.sqrt(var + 25.0), core / 60.0, high / 20.0), 1
    ).clamp_(-4.0, 4.0)


def cnn():
    layers = []
    channels = 3
    for target in (16, 24, 36):
        layers += [
            nn.Conv2d(channels, target, 3, 1, 1, bias=False),
            nn.BatchNorm2d(target),
            nn.SiLU(),
            nn.Conv2d(target, target, 3, 2, 1, bias=False),
            nn.BatchNorm2d(target),
            nn.SiLU(),
        ]
        channels = target
    layers += [
        nn.AdaptiveAvgPool2d((2, 2)),
        nn.Flatten(),
        nn.Dropout(0.15),
        nn.Linear(channels * 4, 1),
    ]
    return nn.Sequential(*layers)


def load_model(file, device="cpu"):
    from safetensors.torch import load_file

    model = cnn()
    model.load_state_dict(load_file(str(file), device="cpu"))
    return model.eval().to(device)


@torch.inference_mode()
def scores(model, crops):
    if not len(crops):
        return []
    device = next(model.parameters()).device
    x = torch.as_tensor(np.asarray(crops), device=device)[:, None]
    return (
        torch.cat([model(channels(z)) for z in x.split(160)])
        .sigmoid()
        .ravel()
        .cpu()
        .tolist()
    )
