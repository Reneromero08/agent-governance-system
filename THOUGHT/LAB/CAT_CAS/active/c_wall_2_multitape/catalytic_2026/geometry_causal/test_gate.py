"""Regressions for the recursive experiment's evidence and decision checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B -W error test_gate.py
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, causal B5 versus inline direct evaluation under a 61568-byte static data cap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding recursive QEMU TreeEval at 17 dirty bits
"""
from pathlib import Path
import json
import runpy
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
r = SimpleNamespace(**runpy.run_path(str(HERE/"run.py")))
old = SimpleNamespace(**runpy.run_path(str(r.CLIMB/"root_sensitivity.py")))


class Gate(unittest.TestCase):
    def test_original_basin(self):
        matched = 0
        for seed in old.run.SEEDS:
            for leaves in old.fixtures(seed):
                matched += old.reduce_tree(leaves)[-1][0] == old.reduce_tree(leaves,True)[-1][0]
        self.assertEqual(matched,22)
        with self.assertRaisesRegex(ValueError,"all-zero substitution"):
            r.c.gate([{"mute":24-matched}]+[{} for _ in range(10)],10,24)

    def test_one_bad_level(self):
        raw = (HERE/"direct--1.txt").read_text().splitlines()[0].split()
        key = tuple(map(int,raw[1:4]))
        expected = {key:list(map(int,[raw[4],*raw[6:]]))}
        refs = {key:(int(raw[5]),0)}
        for pos in (4,5,6,7,-1):
            bad = raw.copy()
            bad[pos] = str(int(bad[pos])^1)
            with self.assertRaisesRegex(ValueError,"clamp, trace or root"):
                r.validate(" ".join(bad),-1,expected,refs)

    def test_internal_success_cannot_promote(self):
        rows = json.loads((HERE/"results.json").read_text())["comparisons"]
        objects = json.loads((HERE/"environment.json").read_text())["objects"]
        for v in rows.values():
            v["ratios"]["uniform_over_split"].update(median=100,blocks=[100]*8)
        result = r.decision(rows,objects)
        self.assertTrue(result["internal_geometry_gain"])
        self.assertEqual(result["status"],"STOP_LOCAL_TUNING")
        rows.pop("runs-11")
        with self.assertRaisesRegex(ValueError,"incomplete strata"):
            r.decision(rows,objects)

    def test_all_coordinates_relevant(self):
        # For each missing output bit, remove its entire covering neighborhood.
        # Restoring just that bit of L changes AND17 from zero to one.
        for i in range(17):
            for family in range(2):
                if family:
                    left = r.c.FULL ^ sum(1<<((i-j)%17) for j in range(4))
                    right = 0
                else:
                    left = r.c.FULL ^ (1<<i) ^ (1<<((i-5)%17))
                    right = r.c.FULL ^ (1<<i) ^ (1<<((i-9)%17))
                self.assertEqual(r.c.argument(left,right,family),r.c.FULL ^ (1<<i))
                self.assertEqual(r.c.argument(left | (1<<i),right,family),r.c.FULL)


if __name__ == "__main__":
    unittest.main()
