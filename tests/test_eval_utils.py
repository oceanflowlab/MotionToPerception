"""Unit tests for evaluation provenance, sample accounting, and metric summaries."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluation_utils import (
    expected_samples,
    file_fingerprint,
    metric_summary,
    parse_batch_limit,
    write_json,
)


class EvaluationUtilsTest(unittest.TestCase):
    def test_expected_samples_full_and_limited(self):
        self.assertEqual(expected_samples(4646, 32, None), 4646)
        self.assertEqual(expected_samples(4646, 32, 1.0), 4646)
        self.assertEqual(expected_samples(4646, 32, 2), 64)
        self.assertEqual(expected_samples(100, 32, 0.5), 64)

    def test_parse_batch_limit(self):
        self.assertEqual(parse_batch_limit("5"), 5)
        self.assertAlmostEqual(parse_batch_limit("0.25"), 0.25)
        self.assertAlmostEqual(parse_batch_limit("1.0"), 1.0)
        with self.assertRaises(Exception):
            parse_batch_limit("0")
        with self.assertRaises(Exception):
            parse_batch_limit("1.5")

    def test_metric_summary_single_and_multi_rep(self):
        single = metric_summary([0.6131])
        self.assertAlmostEqual(single["mean"], 0.6131)
        self.assertIsNone(single["conf_interval"])
        self.assertEqual(single["replications"], 1)

        multi = metric_summary([0.58, 0.60, 0.62])
        self.assertAlmostEqual(multi["mean"], 0.60)
        self.assertGreater(multi["conf_interval"], 0.0)
        self.assertEqual(multi["replications"], 3)

        with self.assertRaises(ValueError):
            metric_summary([float("nan")])

    def test_file_fingerprint_and_atomic_write_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "metrics.json"
            write_json(target, {"seed": 1295, "FID": 0.1037, "R1": 0.5970})
            loaded = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(loaded["seed"], 1295)

            fp = file_fingerprint(target)
            self.assertEqual(len(fp["sha256"]), 64)
            self.assertEqual(fp["bytes"], target.stat().st_size)

            with self.assertRaises(ValueError):
                write_json(target, {"bad": float("inf")})


if __name__ == "__main__":
    unittest.main()
