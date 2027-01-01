# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""A causal estimate of what surrounds a proposed object. No manual horizon, no scene metadata."""

import cv2
import numpy as np
import torch

LABELS = (
    [119],
    [99, 103, 113],
    [0, 1, 2, 3, 5, 6, 7, 8, 98, 100, 123],
    [9, 10, 11, 82, 91, 101, 109, 110, 111, 112, 117, 129, 131],
    [116, 124, 125, 130],
    [4, 14],
)


def refresh(i):
    return i in (0, 5, 22) or i % 150 == 0


class Regions:
    def __init__(self, home, device):
        from transformers import EomtForUniversalSegmentation

        self.device = device
        self.model = (
            EomtForUniversalSegmentation.from_pretrained(
                str(home), local_files_only=True
            )
            .to(device)
            .eval()
        )
        cfg = self.model.config
        if (
            cfg.id2label[119] != "sky-other-merged"
            or cfg.id2label[103] != "sea"
            or cfg.id2label[100] != "road"
        ):
            raise ValueError("Incorrect scene label order")
        groups = np.zeros((len(LABELS), 133), "float32")
        for k, idx in enumerate(LABELS):
            groups[k, idx] = 1
        self.groups = torch.as_tensor(groups, device=device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def forward(self, im):
        h, w = im.shape[:2]
        s = 640 / max(h, w)
        u = max(1, round(w * s))
        v = max(1, round(h * s))
        a = cv2.cvtColor(
            cv2.resize(im, (u, v), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB
        )
        x = (
            torch.from_numpy(a)
            .to(self.device)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .div_(255.0)
        )
        x = (x - self.mean) / self.std
        x = torch.nn.functional.pad(x, (0, 640 - u, 0, 640 - v))
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=str(self.device).startswith("cuda"),
        ):
            out = self.model(pixel_values=x)
        m = out.masks_queries_logits[0].float().sigmoid()
        p = out.class_queries_logits[0].float().softmax(-1)[:, :-1]
        strength = p.max(-1).values
        weight = self.groups @ p.T * ((strength - 0.04) * 3.2).clip(0, 1)[None, :]
        z = torch.stack([(q[:, None, None] * m).amax(0) for q in weight])
        return (
            z[:, : max(1, round(v / 4)), : max(1, round(u / 4))]
            .permute(1, 2, 0)
            .mul(255)
            .round()
            .byte()
            .cpu()
            .numpy()
        )


class Field:
    def __init__(self):
        self.current = None
        self.step = 0

    def update(self, grid=None):
        if grid is not None:
            a = grid.astype("float32") * (1 / 255.0)
            if self.current is None or a.shape != self.current.shape:
                self.current = a
            else:
                self.current = 0.52 * self.current + 0.48 * a
            self.rebuild()
        self.step += 1

    def rebuild(self):
        p = self.current
        a = p[:, :, 0]
        smooth = cv2.morphologyEx(
            a, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        self.view = np.concatenate(
            [
                p,
                cv2.blur(smooth, (5, 5))[:, :, None],
                cv2.dilate(
                    smooth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                )[:, :, None],
            ],
            -1,
        )
        self.coverage = float(np.mean(a > 0.35))

    def query(self, X):
        if not len(X):
            return np.empty((0, 11))
        y, x = self.view.shape[:2]
        ii = np.clip((X[:, 16] * y).astype(int), 0, y - 1)
        jj = np.clip((X[:, 15] * x).astype(int), 0, x - 1)
        vals = self.view[ii, jj]
        env = []
        for i, j, row in zip(ii, jj, X):
            side = max(3, min(23, round(row[17] * x / 1280 * 0.83)))
            z = self.view[
                max(0, i - side) : i + side + 1, max(0, j - side) : j + side + 1, 0
            ]
            env.append([float(z.mean()), float(z.max()), self.coverage])
        return np.column_stack([vals, env])
