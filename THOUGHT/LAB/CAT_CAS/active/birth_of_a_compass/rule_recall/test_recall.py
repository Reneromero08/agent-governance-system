"""Test rule numbering, eligibility, causal timing, controls and loss accounting.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_recall
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 recognizing a returning geometry after loss of trust
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import json
import unittest

from slot import DEN, HERE, UNIT, Store, Validator, apply_rule, frozen_policy, library, player
from acquisition import PAID, targets, schedule
from CAT_CAS.active.birth_of_a_compass.rule_recall.scores import score, AREA
from CAT_CAS.active.birth_of_a_compass.rule_recall.diagnostic import diagnostic


def confident(h):
    v = [0]*112
    v[h], v[-1] = 90, 10
    return tuple(v)


def learn():
    store = Store()
    for _ in range(3):
        store.update(confident(42), 0, UNIT, 0, 1, 0)
    return store


class RuleTests(unittest.TestCase):
    def test_all_signs_shifts_and_faces(self):
        for x in (0, (1 << 48)-1, 0x13579abcbeef, 167596981874256):
            words = library.translations(x)
            self.assertEqual([apply_rule(k, x) for k in range(96)], list(words))
            for h in range(96):
                self.assertEqual(apply_rule(h ^ 1, x) ^ words[h], 65535)

    def test_storage_requires_three_and_excludes_reference(self):
        v = Store()
        for h in (0, 0, 0, 42, 42, 94, 94):
            v.update(confident(h), 0, 0, 0, 0, 0)
            self.assertEqual(v.rule, -1)
        v.update(confident(94), 0, 0, 0, 0, 0)
        self.assertEqual(v.rule, 94)

    def test_abandonment_and_freeze(self):
        v = learn()
        for _ in range(3):
            v.update(confident(94), 0, 1+UNIT//2, 0, 0, 0)
        self.assertIsNone(v.validator)
        v.update(confident(94), 0, UNIT//2, 0, 0, 0)
        self.assertEqual(v.validator, Validator(42, 0))
        self.assertEqual(v.swapped, Validator(40, 0))
        for _ in range(5):
            v.update(None, None, None, 0, 0, 0)
        self.assertEqual(v.validator, Validator(42, 5))
        v.update(None, None, None, 0, 0, 1)
        self.assertEqual(v.validator, Validator(42, 0))

    def test_exact_twenty_percent(self):
        v = learn()
        state = [0]*112
        state[42], state[100] = 20, 80
        for _ in range(2):
            v.update(state, 0, 0, 0, 0, 0)
            self.assertIsNone(v.validator)
        v.update(state, 0, 0, 0, 0, 0)
        self.assertIsNotNone(v.validator)

    def test_alias_depends_on_probe(self):
        spec = schedule(1303)
        for j in range(16):
            row = dict(s=1303, i=spec["fork"], q=j, truth=[0x55aa, 0xaaaa])
            b, _, _, alias = targets(row, spec, [0]*96)
            self.assertEqual((b ^ alias).bit_count(), 8)
            self.assertEqual((b ^ alias) >> j & 1, 0)

    def test_five_answers_and_one_new_panel(self):
        first = 3*96
        rows = list(map(json.loads, PAID.read_bytes().splitlines()))[first:first+69]
        a, b = player(frozen_policy()), player(frozen_policy())
        for ob in (a, b):
            next(ob)
            for x, j, bits in rows[:16]:
                ob.send((x, j, bits[0]))
        for i, (x, j, bits) in enumerate(rows[16:], 16):
            one, two = a.send(x), b.send(x)
            self.assertEqual(one, two)
            if i == 63:
                self.assertEqual(one.run, 0)
            if 63 <= i < 68:
                self.assertFalse(one.active("recall"))
            if i == 68:
                self.assertTrue(one.active("recall"))
                self.assertEqual(one.h, 42)
                self.assertEqual(one.mass, 23348999)
                self.assertEqual(one.forecast("recall"), tuple(DEN*(38694 >> n & 1) for n in range(16)))
                c = score(one, 38694, j, library.translations(x), [])
                self.assertEqual(c["recall"], 0)
                self.assertEqual(c["fresh"], 4*AREA)
                self.assertEqual(c["unpaid_fresh"], 15*AREA//4)
            a.send((j, bits[0]))
            b.send((j, bits[0] ^ int(i == 68)))
        self.assertEqual(a.send(0).run, 6)
        self.assertEqual(b.send(0).run, 0)

    def test_names_and_outcomes(self):
        d = json.loads((HERE / "results.json").read_bytes())
        self.assertTrue(d["passed"])
        self.assertEqual(d["counts"]["strict"], 58)
        self.assertEqual(d["counts"]["no_carry"], 26)
        self.assertEqual(d["ever"]["shuffle"]["recall"], 42)
        self.assertEqual(d["summary"]["late_alias"]["brier"]["recall"], .5)

    def test_available_questions(self):
        out = diagnostic()
        r = next(x for x in out["cases"] if x["s"] == 1303)
        self.assertEqual(r["sites"], [1, 5, 8, 13])
        self.assertEqual((r["q"], r["eliminations"]), (9, 0))


if __name__ == "__main__":
    unittest.main()
