# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Compact verifier on detections. No point labels, source IDs, confidences or positions as inputs."""

import torch
import torch.nn.functional as F
from torch import nn


def conv(a, b, stride=1, k=3):
    return nn.Sequential(
        nn.Conv2d(a, b, k, stride, k // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class SkyNet(nn.Module):
    def __init__(self, temporal=True, width=16):
        super().__init__()
        self.temporal = temporal
        w = width
        self.backbone = nn.Sequential(
            conv(6 if temporal else 4, w, 2, 5),
            conv(w, w),
            conv(w, 2 * w, 2),
            conv(2 * w, 2 * w),
            conv(2 * w, 3 * w, 2),
            conv(3 * w, 3 * w),
            conv(3 * w, 4 * w, 2),
        )
        self.top = nn.Sequential(
            nn.Flatten(),
            nn.Linear(w * 4 * 9, 48),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(48, 1),
        )

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            a = x[:, 0:1]
            middle = a.mean((-2, -1), keepdim=True)
            z = a - middle
            scale = (z.square().mean((-2, -1), keepdim=True) + 12.25).rsqrt()
            edge = a - F.avg_pool2d(a, 5, 1, 2, count_include_pad=False)
            detail = a - F.avg_pool2d(a, 11, 1, 5, count_include_pad=False)
            features = [
                (z * scale).clamp(-6, 6),
                (z * 0.055).clamp(-4, 4),
                (edge * scale * 4).clamp(-6, 6),
                (detail * scale * 2).clamp(-6, 6),
            ]
            if self.temporal:
                t = a - x[:, 1:]
                features.append(
                    ((t - t.mean((-2, -1), keepdim=True)) * scale).clamp(-6, 6)
                )
            v = torch.cat(features, dim=1).contiguous(memory_format=torch.channels_last)
        return self.top(self.backbone(v)).flatten().float()
