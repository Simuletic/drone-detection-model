# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Run with the complete bundle or set SIMULETIC_DRONE_WEIGHTS first."""

import json
import os
import tempfile
import unittest
from pathlib import Path

import cv2
from simuletic_drone import DroneDetector
from simuletic_drone.__main__ import run
from simuletic_drone.weights import verify

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "examples"
BUNDLE = Path(os.environ.get("SIMULETIC_DRONE_WEIGHTS", ROOT))


class FileTests(unittest.TestCase):
    def test_incomplete(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(FileNotFoundError):
                verify(t)


@unittest.skipUnless(
    (BUNDLE / "weights").is_dir() or (BUNDLE / "verification").is_dir(),
    "Needs local Community weights",
)
class LocalTests(unittest.TestCase):
    def test_image(self):
        model = DroneDetector(mode="image", weights=BUNDLE, offline=True, device="cpu")
        image = cv2.imread(str(ASSETS / "pair.jpg"))
        out = model.predict(image)
        self.assertEqual(len(out.detections), 2)
        self.assertTrue(out.drone_present)
        self.assertEqual(
            sorted(round(d.cy / 1024, 2) for d in out.detections), [0.21, 0.25]
        )
        with self.assertRaises(ValueError):
            model.predict(None)
        with self.assertRaises(ValueError):
            model.feed([image])
        with self.assertRaises(ValueError):
            model.predict(image[:, :, 0])

    def test_video(self):
        model = DroneDetector(weights=BUNDLE, offline=True, device="cpu")
        im = cv2.resize(cv2.imread(str(ASSETS / "cloud.jpg")), (640, 640))
        self.assertFalse(model.feed([im, im]))
        with self.assertRaises(ValueError):
            model.feed([im[:450]])
        sent = model.feed(im)
        self.assertEqual(
            [(a.sample, a.lookahead) for a in sent + model.finish()],
            [(0, 2), (1, 1), (2, 0)],
        )
        self.assertEqual(model.finish(), [])
        with self.assertRaises(ValueError):
            model.feed(im)
        model.reset()
        self.assertFalse(model.feed(im))
        self.assertEqual(model.finish()[0].lookahead, 0)

    def test_recording_output(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            file = tmp / "clip.avi"
            writer = cv2.VideoWriter(
                str(file), cv2.VideoWriter_fourcc(*"MJPG"), 25, (512, 512)
            )
            self.assertTrue(writer.isOpened())
            im = cv2.resize(cv2.imread(str(ASSETS / "runway.jpg")), (512, 512))
            for _ in range(13):
                writer.write(im)
            writer.release()
            model = DroneDetector(weights=BUNDLE, offline=True, device="cpu")
            out = tmp / "results"
            report = run(file, out, model, batch=2)
            self.assertEqual(report["samples"], 3)
            records = [
                json.loads(line)
                for line in (out / "predictions.jsonl").read_text().splitlines()
            ]
            self.assertEqual([r["source_frame"] for r in records], [0, 5, 10])
            self.assertEqual(len((out / "labels.csv").read_text().splitlines()), 4)
            self.assertEqual(cv2.imread(str(out / "sky-mask.png"), 0).shape, (512, 512))
            cap = cv2.VideoCapture(str(out / "preview.mp4"))
            try:
                self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
            finally:
                cap.release()
            with self.assertRaises(FileExistsError):
                run(file, out, model)


if __name__ == "__main__":
    unittest.main()
