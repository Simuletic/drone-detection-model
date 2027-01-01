# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Inference on daytime colour images or a single fixed camera sampled at 5 Hz."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from ._engine import (
    aerial17,
    align17,
    clearsky17,
    contrast17,
    decision17,
    election17,
    fine17,
    flow17,
    optic16,
    policy17,
    scene17,
    twin17,
)
from ._engine.decide16 import Combine
from ._engine.frame16 import Engine
from ._engine.pixel17 import History
from ._engine.skywatch16 import measurements
from ._engine.verifier16 import SkyVerifier
from .weights import PACKAGE, locate


@dataclass(frozen=True)
class Detection:
    """Coordinates are in input pixels. Rank is an ordering score."""

    rank: float
    cx: float
    cy: float
    width: float
    height: float

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (
            self.cx - self.width / 2,
            self.cy - self.height / 2,
            self.cx + self.width / 2,
            self.cy + self.height / 2,
        )


@dataclass(frozen=True)
class Prediction:
    sample: int
    lookahead: int
    detections: tuple[Detection, ...]

    @property
    def drone_present(self) -> bool:
        return bool(self.detections)

    def as_dict(self):
        return {
            "sample": self.sample,
            "lookahead_samples": self.lookahead,
            "drone_present": self.drone_present,
            "detections": [
                {"xyxy": list(d.xyxy), "rank": d.rank} for d in self.detections
            ],
        }


def _validate(im):
    if (
        not isinstance(im, np.ndarray)
        or im.dtype != np.uint8
        or im.ndim != 3
        or im.shape[2] != 3
    ):
        raise ValueError("Pass H × W × 3 uint8 BGR pixels from OpenCV.")
    h, w = im.shape[:2]
    if min(w, h) < 96 or w > 3840 or h > 2160 or not 0.55 <= w / h <= 3.2:
        raise ValueError(
            "Use a colour frame from 96 × 96 to 3840 × 2160 with a conventional aspect ratio."
        )


def _prediction(index, delay, rows):
    return Prediction(index, delay, tuple(Detection(*map(float, b)) for b in rows))


class DroneDetector:
    """Use mode='video' for a single scene at 5 Hz or mode='image' for independent stills.

    feed() returns zero or more results. Call finish() once at the end and reset()
    when the view changes. The default video region is the open sky estimated
    from the first frame. Image mode examines the entire image.
    """

    def __init__(
        self, *, mode="video", device="auto", weights=None, offline=False, open_sky=None
    ):
        if mode not in ("image", "video") or device not in ("auto", "cpu", "cuda"):
            raise ValueError("Choose video or image mode and auto, cpu or cuda.")
        if mode == "image" and open_sky:
            raise ValueError("The fixed sky region is for video only.")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Use device='cpu' or install CUDA-enabled PyTorch."
            )
        self.mode = mode
        self.open_sky = mode == "video" if open_sky is None else bool(open_sky)
        root = locate(weights, offline=offline)
        self.rules = json.loads((PACKAGE / "rules.json").read_text(encoding="utf-8"))
        config = self.rules["engine"]
        self.engine = Engine(
            config, device, root, False
        )  # all files verified in locate()
        self.device = self.engine.device
        self.fusion = Combine(
            config["profiles15"]["daytime"], self.rules["fusion"], ("v16",)
        )
        models = root / "weights" / "verification"
        self.temporal = decision17.network(models / "temporal.safetensors")
        if mode == "video":
            nets = [
                optic16.load_model(models / (key + ".safetensors"), "cpu")
                for key in ("real", "mixed", "weather")
            ]
            self.verify = SkyVerifier(self.rules["optics"], nets)
            self.detail = fine17.load(models / "detail.safetensors", self.device)
        self.reset()

    def reset(self):
        self.engine.reset()
        self.fusion.reset()
        if self.mode == "video":
            self.verify.reset()
        self.history = History()
        self.buffer = deque(maxlen=9)
        self.size = self.scene = self.sky_grid = None
        self.seen = self.returned = 0
        self.closed = False

    def _candidates(self, frames):
        still = self.mode == "image"
        x = self.engine.observations(frames, still)
        boxes = self.fusion.apply(x, still)
        for im, item in zip(frames, boxes, strict=True):
            raw = item["v16"][0]
            x = np.asarray(self.history.read(im, raw, still), np.uint8).reshape(
                -1, 3, 48, 48
            )
            z = np.asarray([measurements(im, b) for b in raw], np.float32).reshape(
                -1, 7
            )
            yield (
                im,
                raw,
                x,
                z,
                contrast17.describe(x),
                decision17.classifier(self.temporal, x),
            )

    @torch.inference_mode()
    def predict(self, image: np.ndarray) -> Prediction:
        """Score one independent BGR image. This has no motion history or sky mask."""
        if self.mode != "image":
            raise ValueError("Use mode='image' for stills.")
        _validate(image)
        _, raw, _, z, a, logits = next(self._candidates([image]))
        f = aerial17.current(
            raw, z, a, {"hard-09": logits}, policy17.Support(), image.shape[1], True
        )
        keep = np.flatnonzero(aerial17.apply(f, self.rules["photo"]))
        return _prediction(0, 0, (raw[i] for i in keep))

    @torch.inference_mode()
    def feed(self, frames) -> list[Prediction]:
        """Pass one BGR frame or up to eight consecutive samples in chronological order."""
        if self.mode != "video":
            raise ValueError("Use mode='video' for a recording.")
        if self.closed:
            raise ValueError("Call reset() before starting a new recording.")
        if isinstance(frames, np.ndarray) and frames.ndim == 3:
            frames = [frames]
        frames = list(frames)
        if not frames:
            return []
        if len(frames) > 8:
            raise ValueError("Use batches of up to eight samples.")
        for im in frames:
            _validate(im)
            if im.shape != (self.size or frames[0].shape):
                raise ValueError(
                    "Resolution changed. Start a new camera view with reset()."
                )
        if self.size is None:
            self.size = frames[0].shape
            # The fixed mask in the study was computed in full FP32. Reduced
            # precision can move a boundary cell across the sky threshold.
            if self.device == "cuda":
                prior = torch.get_float32_matmul_precision()
                try:
                    torch.set_float32_matmul_precision("highest")
                    grid = self.engine.scene_net.forward(frames[0])
                finally:
                    torch.set_float32_matmul_precision(prior)
            else:
                grid = self.engine.scene_net.forward(frames[0])
            self.scene = scene17.field(grid)
            self.sky_grid = (
                cv2.erode(
                    grid[:, :, 0],
                    np.ones((3, 3), np.uint8),
                    borderType=cv2.BORDER_REPLICATE,
                )
                >= 128
            )
        h, w = self.size[:2]
        points = []
        for start in range(0, len(frames), 5):
            gray = [
                cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) for a in frames[start : start + 5]
            ]
            points.extend(fine17.detect(self.detail, gray, minimum=0.05, limit=115))
        out = []
        for (im, raw, x, z, a, logits), peaks in zip(
            self._candidates(frames), points, strict=True
        ):
            idx = self.verify.apply(im, raw)
            dense = clearsky17.proposals(peaks)
            textures = clearsky17.measure(im, dense)
            hist = align17.prepare(
                raw, w, align17.vector(raw, z, a, logits), flow17.features(x)
            )
            links, nodes = twin17.encode(raw, dense, textures, w)
            state = {
                "width": w,
                "boxes": raw,
                "resolved": [raw[j] for j in idx["resolved"]],
                "tracked": [raw[j] for j in idx["tracked"]],
                "dense": dense,
                "sky": scene17.scores(self.scene, dense, w, h),
            }
            self.buffer.append((self.seen, state, hist, links, nodes))
            self.seen += 1
            if self.seen - self.returned >= 3:
                out.append(self._emit())
        return out

    def _inside(self, box):
        h, w = self.sky_grid.shape
        y = int(box[2] * h / self.size[0])
        x = int(box[1] * w / self.size[1])
        return self.sky_grid[max(0, min(h - 1, y)), max(0, min(w - 1, x))]

    def _emit(self):
        """Combine up to six past samples with a maximum of two future samples."""
        t = self.returned
        index = t - self.seen + len(self.buffer)
        key, q, now, paired, peaks = self.buffer[index]
        if key != t:
            raise RuntimeError("Video sample ordering error")
        h, w = self.size[:2]
        prior = [
            (j - t, n) for j, _, n, _, _ in self.buffer if -6 <= j - t <= 2 and j != t
        ]
        cols = twin17.combine(align17.trails(now, prior), paired)
        delayed = align17.v16buffer(
            q, [r for j, r, _, _, _ in self.buffer if t < j <= t + 2], w
        )
        raw = q["boxes"]
        extra = election17.legacy(
            cols,
            raw,
            q["resolved"],
            q["tracked"],
            delayed,
            scene17.scores(self.scene, raw, w, h),
        )
        history = [
            (j - t, n) for j, _, _, _, n in self.buffer if -6 <= j - t <= 2 and j != t
        ]
        ids, x = election17.longpath(
            peaks, history, w, election17.associated(raw, q["dense"]), q["sky"]
        )
        keep, added = election17.respond(
            q, extra, ids, x, {"pilot": self.rules["pilot"]}
        )
        selected = [raw[j] for j in keep["pilot"]] + added.get("pilot", [])
        if self.open_sky:
            selected = [b for b in selected if self._inside(b)]
        self.returned += 1
        return _prediction(t, min(2, self.seen - t - 1), selected)

    def finish(self) -> list[Prediction]:
        """Return the remaining samples even if the recording ends after one frame."""
        if self.mode != "video":
            raise ValueError("finish() is only for video.")
        self.closed = True
        return [self._emit() for _ in range(self.seen - self.returned)]
