# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Independent COCO ground-object check on current frame. No bird or aircraft classes."""

import torch

from .predict import Detect, letter, to_tensor

known = [
    1,
    2,
    3,
    4,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    14,
    15,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    27,
    28,
    31,
    33,
]


class Ground(Detect):
    @torch.inference_mode()
    def forward(self, ims):
        x = to_tensor(ims, self.device)
        o = self.net(pixel_values=x)
        score, c = o.logits[:, :, known].sigmoid().max(dim=-1)
        s, idx = score.topk(45)
        b = torch.gather(o.pred_boxes, 1, idx[:, :, None].expand(-1, -1, 4))
        labels = c.gather(1, idx)
        return torch.cat([s[:, :, None], b, labels[:, :, None]], -1).cpu().numpy()

    def spot(self, ims, sz):
        inp, geo = zip(*[letter(im, sz) for im in ims])
        z = self.forward(inp)
        result = []
        for a, vec, (l, t, w, h) in zip(ims, z, geo):
            H, W = a.shape[:2]
            bs = []
            for s, x, y, u, v, c in vec.tolist():
                if s < 0.2:
                    break
                x = (x * sz - l) * W / w
                y = (y * sz - t) * H / h
                if 0 <= x < W and 0 <= y < H:
                    bs.append(
                        [
                            known[int(c)],
                            round(s, 6),
                            *[
                                round(j, 5)
                                for j in [x, y, u * sz * W / w, v * sz * H / h]
                            ],
                        ]
                    )
            result.append(bs)
        return result
