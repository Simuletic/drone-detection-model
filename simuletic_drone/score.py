# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Score reviewed frames from one recording. Blank rows never count as negatives."""

from __future__ import annotations

import argparse
import csv
import json
import math
from itertools import zip_longest
from pathlib import Path


def fraction(n, d):
    return round(n / d, 8) if d else None


def matched(box, x, y):
    left, top, right, bottom = map(float, box)
    return (
        1.5 <= right - left <= 60
        and 1.5 <= bottom - top <= 60
        and abs((left + right) / 2 - x) <= 10
        and abs((top + bottom) / 2 - y) <= 10
    )


def evaluate(predictions, references):
    """Match one manual label per sampled frame and optionally one drone centre."""
    tp = tn = fp = fn = uncertain = located = marked = bursts = wrong = 0
    last = None
    for i, (p, r) in enumerate(zip_longest(predictions, references)):
        if p is None or r is None:
            raise ValueError("Prediction and label counts differ.")
        if not (
            int(r["sample"]) == p["sample"] == i
            and int(r["source_frame"]) == p["source_frame"]
            and float(r["seconds"]) == p["seconds"]
        ):
            raise ValueError(
                f"Sample {i} is out of sync. Use the template from this run."
            )
        status = r["reference"].strip().lower()
        x, y = r["cx"].strip(), r["cy"].strip()
        if status not in ("yes", "no", "skip"):
            raise ValueError(
                f"Label sample {i} as yes, no or skip. Blank labels are never negatives."
            )
        if bool(x) != bool(y) or ((x or y) and status != "yes"):
            raise ValueError(
                f"Only positive labels may have a centre. Enter both coordinates for sample {i}."
            )
        pred = bool(p["detections"])
        if pred != p["drone_present"]:
            raise ValueError(f"Inconsistent prediction in sample {i}.")
        if status == "no":
            if pred:
                fp += 1
                if last is None or i - last >= 10:
                    bursts += 1
                last = i
            else:
                tn += 1
            continue
        last = None
        if status == "skip":
            uncertain += 1
            continue
        if pred:
            tp += 1
        else:
            fn += 1
        if x:
            x, y = float(x), float(y)
            if not (
                math.isfinite(x)
                and math.isfinite(y)
                and 0 <= x < p["width"]
                and 0 <= y < p["height"]
            ):
                raise ValueError(
                    f"Centre outside sample {i}. Use coordinates from the analysed frame."
                )
            marked += 1
            hit = any(matched(a["xyxy"], x, y) for a in p["detections"])
            located += int(hit)
            wrong += int(pred and not hit)
    positives, negatives = tp + fn, tn + fp
    if not positives + negatives:
        raise ValueError("No reviewed samples.")
    both = bool(positives and negatives)
    return {
        "true_positive": tp,
        "false_negative": fn,
        "false_positive": fp,
        "true_negative": tn,
        "positive_frames": positives,
        "negative_frames": negatives,
        "skipped": uncertain,
        "presence_recall": fraction(tp, positives),
        "presence_precision": fraction(tp, tp + fp) if both else None,
        "presence_accuracy": fraction(tp + tn, positives + negatives) if both else None,
        "false_positive_rate": fraction(fp, negatives),
        "false_bursts": bursts,
        "negative_seconds": negatives / 5,
        "positive_frames_with_a_centre": marked,
        "strict_matches": located,
        "flagged_without_a_strict_match_on_marked_frames": wrong,
        "strict_location_recall": fraction(located, marked),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Review one 5 Hz recording with a completed labels.csv."
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--labels", type=Path, help="A completed copy of labels.csv from this recording"
    )
    args = parser.parse_args()
    root = args.directory
    report = json.loads((root / "summary.json").read_text())
    if report["mode"] != "video" or report["sample_hz"] != 5:
        parser.error("Score one 5 Hz video at a time.")
    with (
        (root / "predictions.jsonl").open(encoding="utf-8") as p,
        (args.labels or root / "labels.csv").open(
            newline="", encoding="utf-8-sig"
        ) as file,
    ):
        result = evaluate((json.loads(s) for s in p), csv.DictReader(file))
    if (
        result["positive_frames"] + result["negative_frames"] + result["skipped"]
        != report["samples"]
    ):
        parser.error("The result count does not match the video summary.")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
