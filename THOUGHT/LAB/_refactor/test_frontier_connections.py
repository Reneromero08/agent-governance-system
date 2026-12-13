"""Regression tests for the two board replies, including negative controls."""
from pathlib import Path
import unittest
from unittest.mock import patch


class FrontierTests(unittest.TestCase):
    def setUp(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy required for the frontier probes")
        if __package__:
            from . import draw_ten, panel_overlap
        else:
            import draw_ten
            import panel_overlap
        self.schedule = draw_ten
        self.geometry = panel_overlap

    def test_anonymous_census(self):
        record = self.geometry.census()
        collisions = record.pop("histogram_counterexamples")
        self.assertEqual(len(collisions), 7)
        for (a, x), (b, y) in collisions:
            self.assertNotEqual(x, y)
            self.assertNotEqual(self.geometry.summary(a), self.geometry.summary(b))
        self.assertEqual(record, dict(shapes=2278, comparisons=382344, siblings=17189,
                                      missed_by_global_max=4766, panels_with_misses=2020,
                                      groups=1596, singletons=1081, mixed_depths=0))

    def test_one_more_level(self):
        hard, easy = self.geometry.counterexample()
        self.assertEqual(hard["summary"], easy["summary"])
        self.assertEqual(hard["summary"], (((1, 0), (12, 5)), (1, 0)))
        for result, expected in ((hard, (9, 35, 64, 2, 2)), (easy, (8, 0, 57, 5, 0))):
            self.assertEqual(result["installed"], 47)
            self.assertEqual(tuple(result[key] for key in
                                   ("depth", "rejection_rows", "balanced_questions",
                                    "distinct_local_splits", "splits_with_rejection")), expected)

    def test_missing_exclusion_and_false_win(self):
        panel = self.geometry
        path = Path(panel.__file__).with_name("height_six_witnesses.txt")
        read = Path.read_bytes
        partial = b"\n".join(row for row in read(path).splitlines() if not row.startswith(b"! 8 "))
        with patch.object(Path, "read_bytes", lambda p: partial if p == path else read(p)):
            with self.assertRaisesRegex(ValueError, "Missing root exclusion"):
                panel.counterexample()
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            panel.verify_policy("+..", [0], 8)

    def test_both_draw_ten_tables(self):
        results = self.schedule.run()
        self.assertEqual(results["reset"]["settled"], 197539370199111429046080)
        self.assertEqual(results["draw_ten"]["settled"], 197804926656696646284972)
        self.assertEqual(results["draw_ten"]["changes"], 394)
        final = results["symmetric"]
        self.assertEqual(final["changes"], 399)
        self.assertEqual(final["improved"], 70)
        self.assertEqual(final["settled"], 197806422649481639558892)
        self.assertEqual(final["minimum_gain_paths"], 30783258517502520)
        self.assertEqual(final["policy_sha256"],
                         "0a4a17b41dfd1492ef19e247340c866c5e45ce546ebc3c4b7aaaac58e479675a")


if __name__ == "__main__":
    unittest.main()
