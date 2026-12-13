"""Check interior points, threshold logic and the two kinds of passing evidence.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh test_witness210.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
import unittest

from gas_boxes208 import ONE, SCALE
from gas_gap208 import point
from witness210 import inside, nearest, trial, attempts, quarantine
from prove210 import balanced, statements
from game210 import signature


class Evidence(unittest.TestCase):
    def test_quarantine(self):
        rows = [dict(packet=0, index=17, valid=False)] + [dict(valid=True)]*31
        m = dict(failed=[17])
        d = dict(rows=rows, valid=False, groups={"first": dict(absent=[0], methods={"m": m})})
        faults = [[17, "wave"], [17, "first triple"]]
        data = dict(legacy=dict(checks=dict(faults=faults)), tests=dict(reference=False),
                    joint=dict(wave_gas=dict(failed=[17])))
        self.assertEqual(quarantine(d, [data]), [17])
        m["failed"] = []
        with self.assertRaises(ValueError):
            quarantine(d, [data])
        m["failed"] = [17]
        faults.append([22, "gas mesh"])
        with self.assertRaises(ValueError):
            quarantine(d, [data])

    def test_edges(self):
        for x in (-5, -4, 4, 5):
            with self.assertRaises(ValueError):
                inside((-4, 4), x)
        self.assertEqual(inside((-4, 4), 3), (3, 3))

    def test_projection(self):
        # 1 / i = -i. Target rectangle contains it.
        result = nearest(ONE, ((0, 0), (SCALE, SCALE)), ((-8, 8), (-2*SCALE, 0)))
        self.assertEqual(result, ((0, 0), (-SCALE, -SCALE)))
        limited = nearest(ONE, ONE, ((0, 3), (2, 5)))
        self.assertEqual(limited, ((2, 2), (3, 3)))

    def test_same_point(self):
        values = [1, -1, 0]
        cells = [(v*SCALE-4, v*SCALE+4) for v in values]
        true = point(values)
        a, b, target = trial([v*SCALE for v in values], cells, [true, true])
        self.assertLess(max(a+b), Q(1, 10**18))
        for z, y in zip(target, true, strict=True):
            self.assertTrue(all(abs(Q(t, SCALE)-Q(v)) < Q(1, 10**7) for t, v in zip(z, y, strict=True)))
        with self.assertRaises(ValueError):
            attempts(cells, values, values, [true, true], [Q(1)]*7)

    def test_padding_does_not_certify_raw(self):
        values = [1, -1, 0]
        cells = [(v*SCALE-4, v*SCALE+4) for v in values]
        true = point(values)
        altered = [[x*(1+1.005e-5), y*(1+1.005e-5)] for x, y in true]
        padded, direct, _ = trial([v*SCALE for v in values], cells, [altered, altered])
        self.assertTrue(all(x < 1 <= y for x, y in zip(padded, direct, strict=True)))

    def test_comparisons(self):
        t = [[Q(min(j, k)) for k in range(4)] for j in range(7)]
        attempts_data = [{"center": {name: [str(r[k]) for r in t] for name in ("direct", "padded")}}
                         for k in range(4)]
        cache = dict(low=signature(t), upper=signature(t), attempts=attempts_data)
        terms = statements(t, cache)
        self.assertEqual(len(terms), 128)
        self.assertEqual(balanced(terms).count("\u2227"), 127)
        cache["upper"]["b"] = "7"
        with self.assertRaises(ValueError):
            statements(t, cache)


if __name__ == "__main__":
    unittest.main()
