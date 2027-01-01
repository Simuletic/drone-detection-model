# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Evaluate one local image or one continuous, constant-rate recording."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

from . import DroneDetector, __version__

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def samples(path, still):
    if still:
        image = cv2.imread(str(path))
        if image is None:
            raise OSError("Unable to decode the input image.")
        yield 0, 0.0, image
        return
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 4])
    try:
        if not cap.isOpened():
            raise OSError("Unable to open the video. Check the codec and file.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or not 4.99 <= fps <= 240:
            raise ValueError(
                f"Expected a known, constant rate of 5–240 fps. Received {fps}."
            )
        i = n = 0
        while cap.grab():
            if i == round(n * fps / 5):
                ok, im = cap.retrieve()
                if not ok:
                    raise OSError(f"Could not decode frame {i}")
                h, w = im.shape[:2]
                if w > 1920:
                    im = cv2.resize(
                        im, (1920, round(h * 1920 / w)), interpolation=cv2.INTER_AREA
                    )
                yield i, round(i / fps, 6), im
                n += 1
            i += 1
        if n == 0:
            raise ValueError("The recording contains no readable frames.")
    finally:
        cap.release()


def draw(image, prediction):
    """Leave the source pixels untouched. Draw a thin box and a readable label."""
    out = image.copy()
    h, w = out.shape[:2]
    for b in prediction.detections:
        l, t, r, d = map(round, b.xyxy)
        x = max(0, min(w - 77, l))
        y = t - 5 if t > 29 else max(17, min(h - 5, d + 22))
        cv2.rectangle(out, (l, t), (r, d), (35, 25, 11), 3, cv2.LINE_AA)
        cv2.rectangle(out, (l, t), (r, d), (85, 236, 255), 1, cv2.LINE_AA)
        cv2.rectangle(out, (x, y - 16), (x + 70, y + 2), (35, 25, 11), -1)
        cv2.putText(
            out,
            "DRONE?",
            (x + 3, y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (85, 236, 255),
            1,
            cv2.LINE_AA,
        )
    return out


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Unable to save {path.name}")


def run(path, out, model, batch=8, preview=True):
    """Return one report per input. The output folder must be fresh or empty."""
    path, out = Path(path), Path(out)
    if not path.is_file():
        raise FileNotFoundError(path)
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError("Please select a new or empty output directory.")
    still = model.mode == "image"
    stream = samples(path, still)
    model.reset()
    pending = {}
    video = None
    n = positive = boxes = emitted = 0
    start = time.perf_counter()
    first = None
    try:
        with (
            (out / "predictions.jsonl").open("x", encoding="utf-8") as file,
            (out / "labels.csv").open("x", newline="", encoding="utf-8") as label,
        ):
            table = csv.writer(label)
            table.writerow(
                ["sample", "source_frame", "seconds", "reference", "cx", "cy"]
            )

            def write(pred):
                nonlocal positive, boxes, emitted, video, first
                if pred.sample != emitted:
                    raise RuntimeError("Unexpected sample ordering.")
                idx, seconds, im = pending.pop(pred.sample)
                h, w = im.shape[:2]
                if emitted == 0 and model.open_sky:
                    mask = cv2.resize(
                        model.sky_grid.astype(np.uint8) * 255,
                        (w, h),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    save(out / "sky-mask.png", mask)
                    if not mask.any():
                        print(
                            "Warning: the estimated sky region is empty. Inspect the mask and try --full-frame."
                        )
                row = {
                    **pred.as_dict(),
                    "source_frame": idx,
                    "seconds": seconds,
                    "width": w,
                    "height": h,
                }
                file.write(
                    json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                )
                table.writerow([pred.sample, idx, seconds, "", "", ""])
                if pred.drone_present:
                    if first is None:
                        first = seconds
                    positive += 1
                boxes += len(pred.detections)
                emitted += 1
                if not preview:
                    return
                marked = draw(im, pred)
                if still:
                    save(out / "preview.jpg", marked)
                else:
                    if video is None:
                        video = cv2.VideoWriter(
                            str(out / "preview.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            5,
                            (w + w % 2, h + h % 2),
                        )
                        if not video.isOpened():
                            raise OSError(
                                "Cannot encode MP4. Retry with --no-preview in a new folder."
                            )
                    if w % 2 or h % 2:
                        marked = cv2.copyMakeBorder(
                            marked, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE
                        )
                    video.write(marked)

            while chunk := list(islice(stream, batch)):
                for entry in chunk:
                    pending[n] = entry
                    n += 1
                images = [q[-1] for q in chunk]
                for pred in [model.predict(images[0])] if still else model.feed(images):
                    write(pred)
            if not still:
                for pred in model.finish():
                    write(pred)
            if emitted != n or pending:
                raise RuntimeError("Some samples were lost.")
    finally:
        stream.close()
        if video is not None:
            video.release()
    elapsed = time.perf_counter() - start
    report = {
        "version": __version__,
        "mode": model.mode,
        "open_sky": model.open_sky,
        "device": str(model.device),
        "samples": n,
        "samples_with_candidates": positive,
        "candidate_boxes": boxes,
        "first_candidate_seconds": first,
        "sample_hz": None if still else 5,
        "batch_size": 1 if still else batch,
        "elapsed_seconds_excluding_load": round(elapsed, 4),
    }
    (out / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Simuletic Drone Detection Model · noncommercial evaluation on local daytime footage"
    )
    parser.add_argument(
        "input", type=Path, help="A still or a single continuous constant-rate video"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New or empty output directory"
    )
    parser.add_argument("--weights", type=Path, help="Local Community bundle directory")
    parser.add_argument("--offline", action="store_true", help="Never download weights")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--full-frame",
        action="store_true",
        help="Disable the default first-frame sky screen for video",
    )
    parser.add_argument("--batch", type=int, choices=range(1, 9), default=8)
    parser.add_argument(
        "--no-preview", action="store_true", help="Skip the annotated media"
    )
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error("Pass a readable local file.")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be a new or empty folder.")
    still = args.input.suffix.lower() in IMAGE_TYPES
    model = DroneDetector(
        mode="image" if still else "video",
        device=args.device,
        weights=args.weights,
        offline=args.offline,
        open_sky=not still and not args.full_frame,
    )
    print(
        json.dumps(
            run(args.input, args.out, model, args.batch, not args.no_preview), indent=2
        )
    )


if __name__ == "__main__":
    main()
