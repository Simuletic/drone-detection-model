# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Independent, single-frame heatmap for very small objects at original image resolution."""

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F


def conv(a, b, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, s, k // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Fine(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            conv(2, 16, 5, 2),
            conv(16, 16),
            conv(16, 32, 3, 2),
            conv(32, 32),
            conv(32, 32),
            conv(32, 32),
            conv(32, 48),
            conv(48, 40),
            conv(40, 24, 1),
        )
        self.head = nn.Conv2d(24, 5, 1)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([-4.0, 0.0, 0.0, 0.1, -0.28]))

    def forward(self, y):
        x = y.float() / 64.0 - 2.0
        z = (
            x
            - F.avg_pool2d(
                x, kernel_size=9, stride=1, padding=4, count_include_pad=False
            )
        ) * 3.0
        return self.head(self.body(torch.cat([x, z.clamp(-4, 4)], 1)))


def load(path, device):
    model = Fine()
    model.load_state_dict(load_file(str(path), device="cpu"))
    return model.eval().to(device=device, memory_format=torch.channels_last)


@torch.inference_mode()
def detect(model, gray, minimum=0.05, limit=140):
    if not len(gray):
        return []
    device = next(model.parameters()).device
    y = torch.from_numpy(np.stack(gray)).to(device).unsqueeze(1)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(y).float()
    score = logits[:, 0:1].sigmoid()
    maxima = F.max_pool2d(score, 5, 1, 2) == score
    s, idx = (
        (score * maxima)
        .flatten(1)
        .topk(min(limit, score.shape[-1] * score.shape[-2]), 1)
    )
    out = logits.flatten(2).transpose(1, 2)
    a = out[torch.arange(len(idx), device=device)[:, None], idx]
    xy = (
        torch.stack([idx % score.shape[-1], idx // score.shape[-1]], -1)
        + 0.5
        + a[:, :, 1:3].clamp(-1, 1)
    ) * 4.0
    wh = a[:, :, 3:].clamp(-1.6, 1.9).exp() * 8.0
    found = torch.cat([s.unsqueeze(-1), xy, wh], -1).cpu().numpy()
    return [b[b[:, 0] >= minimum].tolist() for b in found]
