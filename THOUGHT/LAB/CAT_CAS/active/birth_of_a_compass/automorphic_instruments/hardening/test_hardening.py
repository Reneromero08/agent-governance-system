"""Check malformed predictions, literal Lean inputs and exact decision matrices.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 fresh Maass state identification and numerical error audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
from decimal import Decimal
import json
import re
import unittest

import mpmath as mp
import numpy as np

from capture import HERE
from collocation import scaled_k
from instruments import ReflectionModel
from strict_match import comparison, root_scan, score

from prime_observer import Dirichlet
from reflection import fit_parameter

UNIT = 10**9
LIMIT = 30_000_000


class ScorerTests(unittest.TestCase):
    def test_malformed_signatures_abstain(self):
        proper = [1.,2.,3.]
        invalid = ([], [1.,2.], [1.,1.,3.], [1.,3.,2.], [0.,2.,3.],
                   [1.,2.,float("nan")], [1.,2.,float("inf")], [1.,2.,-3.])
        for row in invalid:
            with self.subTest(row=row):
                self.assertIsNone(comparison(row,proper,3))
                self.assertIsNone(comparison(proper,row,3))
        self.assertIsNone(comparison([],[],0))
        self.assertIsNone(comparison([],[],3))
        result = score([[]],[[]],3)
        self.assertEqual((result["true"], result["false"], result["abstentions"]), (0,0,1))

    def test_fixed_margin_is_inclusive(self):
        self.assertEqual(score([[1.]],[[1.03]],1)["true"],1)
        self.assertEqual(score([[1.]],[[1.030000001]],1)["true"],0)

    def test_panel_row_alignment_and_nearest_ties(self):
        with self.assertRaises(ValueError):
            score([[1.]],[],1)
        self.assertEqual(score([[1.],[1.]],[[1.],[1.]],1)["nearest"],0)

    def test_grid_nodes_need_crossing(self):
        def polynomial(t):
            x = np.asarray(t)
            return 1e-190*(x-.25)**2*(x-.5)
        self.assertEqual(root_scan(polynomial,stop=1.), [.5])
        self.assertEqual(root_scan(lambda t: np.zeros(len(t)),stop=1.), [])


class InstrumentTests(unittest.TestCase):
    def test_contour_shift_against_direct_besselk(self):
        # Includes the low, transition and decaying Bessel regimes.
        x = [2.89,12.,27.,29.,38.,60.]
        r = 26.3
        actual = scaled_k(x,r,256)
        with mp.workdps(48):
            expected = np.array([float((mp.exp(1.3*r)*mp.besselk(1j*r,a)).real) for a in x])
        np.testing.assert_allclose(actual,expected,rtol=1e-9,atol=1e-23)

    def test_widened_fit_at_original_search_width(self):
        row = json.loads((HERE.parent/"inputs.json").read_bytes())
        for form in row["forms"]:
            primes = row["primes"]
            series = Dirichlet(primes,form["weights"])
            old_r, old_loss = fit_parameter(series)
            r,loss = ReflectionModel.build(series).fit(22)
            self.assertAlmostEqual(r,old_r,places=9)
            self.assertAlmostEqual(loss,old_loss,places=14)


class CustodyTests(unittest.TestCase):
    def test_exact_decimal_census_and_lean_literal_rows(self):
        data = json.loads((HERE/"audit.json").read_bytes(),parse_float=Decimal)
        fresh = data["fresh"]
        wave = [r["roots"] for r in fresh["wave"]]
        source = (HERE/"StrictMatch.lean").read_text()
        for count in (5,15):
            prime = [r["budgets"][str(count)]["roots"] for r in fresh["prime"]]
            for section,columns in [("first_three",slice(0,3)),("fourth",slice(3,4))]:
                record = fresh["matches"][f"primes_{count}"][section]
                distances = [[max(abs(x-y) for x,y in zip(w[columns],p[columns],strict=True))*UNIT
                              for p in prime] for w in wave]
                self.assertEqual(distances,record["distances"])
                self.assertEqual(sum(row[i] <= LIMIT for i,row in enumerate(distances)),
                                 record["true"])
                self.assertEqual(sum(i != j and gap <= LIMIT for i,row in enumerate(distances)
                                     for j,gap in enumerate(row)),record["false"])
            if count == 15:
                for name,rows in [("wave",wave),("prime",prime)]:
                    literal = re.search(rf"^def {name} : List Signature := (\[.*?\]\])",
                                        source,re.M | re.S)
                    self.assertIsNotNone(literal)
                    self.assertEqual(json.loads(literal[1]),[[a*UNIT for a in row] for row in rows])

    def test_interval_and_scan_audit(self):
        data = json.loads((HERE/"audit.json").read_bytes())
        original,fresh = data["original"],data["fresh"]
        intervals = original["intervals"]
        self.assertEqual(len(intervals),28)
        self.assertTrue(all(i["valid"] for i in intervals))
        self.assertEqual([(i["state"],i["ordinal"]) for i in intervals
                          if not i["contains_reported"]],[(1,4)])
        displaced = next(i for i in intervals if not i["contains_reported"])
        max_shift = max(abs(Decimal(units)/displaced["scale"]-Decimal(str(displaced["predicted"])))
                        for units in displaced["bracket_units"])
        old_distances = original["strict_reflection"]["fourth"]["distances"][0]
        self.assertTrue(all(abs(d - LIMIT) > UNIT*max_shift for d in old_distances))
        self.assertEqual(sum(len(w["intervals"]) for w in fresh["wave"]),56)
        self.assertTrue(all(i["valid"] and i["contains_reported"]
                            for w in fresh["wave"] for i in w["intervals"]))
        scans = original["wave_grid"]+original["prime_grid"]
        scans += [r["scans"] for kind in ("wave","prime") for r in fresh[kind]]
        self.assertEqual(len(scans),42)
        self.assertTrue(all(not s["changed"] and not s["early"] and not s["early_offset"]
                            for s in scans))
