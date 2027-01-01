# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
import unittest

from simuletic_drone import Detection, Prediction
from simuletic_drone.score import evaluate


def review(labels):
    observations = []
    references = []
    for i, (status, pred, x, y) in enumerate(labels):
        detections = (Detection(0.94, 25.0, 25.0, 10.0, 10.0),) if pred else ()
        row = Prediction(i, 2, detections).as_dict()
        row.update(source_frame=i * 6, seconds=i / 5, width=1920, height=1080)
        observations.append(row)
        references.append(
            {
                "sample": i,
                "source_frame": i * 6,
                "seconds": i / 5,
                "reference": status,
                "cx": x,
                "cy": y,
            }
        )
    return evaluate(observations, references)


class ReviewTests(unittest.TestCase):
    def test_denominators(self):
        r = review(
            [
                ("yes", True, "20", "30"),
                ("yes", True, "75", "51"),
                ("yes", False, "80", "60"),
                ("skip", True, "", ""),
                ("no", False, "", ""),
                ("no", True, "", ""),
            ]
        )
        self.assertAlmostEqual(r["presence_recall"], 2 / 3)
        self.assertAlmostEqual(r["presence_precision"], 2 / 3)
        self.assertAlmostEqual(r["presence_accuracy"], 3 / 5)
        self.assertAlmostEqual(r["strict_location_recall"], 1 / 3)
        self.assertEqual(r["flagged_without_a_strict_match_on_marked_frames"], 1)
        self.assertEqual(r["negative_seconds"], 0.4)
        self.assertEqual(r["skipped"], 1)

    def test_gap_and_boundary(self):
        yes = ("no", True, "", "")
        no = ("no", False, "", "")
        r = review(
            [yes] + [no] * 8 + [yes] + [no] * 9 + [yes, ("skip", True, "", ""), yes]
        )
        self.assertEqual(r["false_bursts"], 3)
        self.assertIsNone(r["presence_recall"])
        self.assertIsNone(r["presence_accuracy"])
        self.assertIsNone(r["presence_precision"])

    def test_sparse_labels(self):
        r = review([("yes", True, "", ""), ("no", False, "", "")])
        self.assertIsNone(r["strict_location_recall"])
        self.assertEqual(r["presence_recall"], 1)
        with self.assertRaises(ValueError):
            review([("", True, "", "")])
        with self.assertRaises(ValueError):
            review([("skip", True, "", "")])
        with self.assertRaises(ValueError):
            review([("yes", True, "5", "")])
        with self.assertRaises(ValueError):
            review([("yes", True, "9999", "2")])
        with self.assertRaises(ValueError):
            evaluate([{}], [])


if __name__ == "__main__":
    unittest.main()
