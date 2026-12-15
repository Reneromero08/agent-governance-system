"""Cross-check the compiled Compass with an independent scalar instrument.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_249
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""

import unittest
from itertools import permutations
from random import Random

from reader249 import Reader, ALL, boundaries, diversify, learn, ring, signatures
from swarm249 import DIRECTIONS


def panel():
    return {i: tuple(int(k >= i//2 + 1) for k in range(8)) for i in range(14)}


class TestCompass(unittest.TestCase):
    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            learn([], [False], [0, 1, 2])
        with self.assertRaises(ValueError):
            learn([[0, 1, 1], [0, 1, 0]], [False], [0, 1, 2])
        with self.assertRaises(ValueError):
            boundaries({0: (0, 1, 0, 1, 0, 1, 0, 1)})
        with self.assertRaises(ValueError):
            Reader(panel(), list(range(1, 280)), opaque=True)
        with self.assertRaises(ValueError):
            signatures([1, 2, 3])
        with self.assertRaises(ValueError):
            Reader(panel(), [1]*279)

    def test_disjoint_requirements(self):
        rows = panel()
        # The nearest smaller and larger replacements change disjoint rows.
        # No other replacement can dodge both tests.
        _, _, blocks = boundaries(rows)
        for a in (1, 2, 4):
            changed = [{i for i, f in rows.items() if f[a] != f[q]}
                       for q in (a-1, a+1)]
            self.assertFalse(changed[0] & changed[1])
            self.assertEqual({tuple(sorted(x)) for x in changed},
                             {tuple(ids) for u, _, ids, _ in blocks if a == u})
            for q in set(range(8)) - {a}:
                self.assertTrue(any(all(rows[i][a] != rows[i][q] for i in ids)
                                    for ids in changed))

    def test_affine(self):
        codes = diversify(110)
        self.assertEqual(len({x for block in codes for x in block}), 660)
        for block in codes:
            self.assertEqual(sum(h.bit_count() for h in block), 33)
            for i, j in permutations(range(11), 2):
                self.assertTrue(any(h >> i & 1 and not h >> j & 1 for h in block))

    def scalar(self, reader, a, q, trigger):
        # No packed oracle, precomputed words or truth reductions.
        history = {}
        def ask(i, u, h, cached):
            key = i, u, h
            if cached != (key in history):
                self.fail("Duplicate or unmeasured endpoint")
            if not cached:
                history[key] = reader.rows[i][q if u == a and h in trigger else u]
            return history[key]

        def batch(b, start, end):
            return sum(ask(reader.sender(b, j), reader.blocks[b][0], reader.patterns[j], False)
                       << (j-start) for j in range(start, end))
        result = reader.audit(batch, ask)
        self.assertEqual(len(history), result["calls"])
        for i, ((u, h), (v, k)) in result["direct"].items():
            self.assertEqual(history[i, u, h], 1)
            self.assertEqual(history[i, v, k], 0)
            self.assertTrue((u, h) != (v, k) and u & v == u and h & k == h)
        return result

    def test_unknown_table(self):
        r = Reader(panel(), ring(), opaque=True)
        self.assertFalse(hasattr(r, "old"))
        rng = Random(250)
        for a, q in DIRECTIONS:
            # Include irregular dense sets and upward-closed sets.
            gates = [{h for h in range(1, ALL+1) if rng.randrange(3) == 0},
                     {h for h in range(1, ALL+1) if h.bit_count() >= 3},
                     {1, 511, ALL}, {ALL}]
            for trigger in gates:
                out = self.scalar(r, a, q, trigger)
                u, v, (_, word) = out["law"]
                self.assertEqual((u, v), (a, q))
                self.assertEqual({h for j, h in enumerate(r.patterns) if word >> j & 1}, trigger)
                self.assertLessEqual(out["identified"], 6*ALL)
                self.assertLessEqual(out["calls"], 6*ALL+3)
                # Exhaust only the potentially affected edges at active A.
                exit_exists = any(h | 1 << j not in trigger for h in trigger for j in range(11))
                for i, f in r.rows.items():
                    reverse = f[a] != f[q] and (f[a] or exit_exists or
                                               any(not f[a | j] for j in (1, 2, 4) if j != a))
                    self.assertEqual(i in out["direct"], bool(reverse))

    def test_last_two_rows(self):
        for n in (278, 279, ALL):
            r = Reader(panel(), ring()[:n])
            final = self.scalar(r, 1, 0, {r.patterns[-1]})
            self.assertEqual(final["calls"], 6*n+1)
            self.assertEqual(final["first"], 6*n)
            self.assertEqual(final["identified"], 6*n)
            self.assertEqual(set(final["direct"]), {0, 1})
            self.assertIsNone(self.scalar(r, 1, 0, set())["law"])

    def test_hidden_outside_window(self):
        r = Reader(panel(), ring()[:279])
        result = self.scalar(r, 4, 6, {ring()[-1]})
        self.assertIsNone(result["law"])
        self.assertEqual(result["direct"], {})

    def test_monotone_change(self):
        r = Reader(panel(), ring())
        # Gain at the entire spare set. Both larger active pairs clear.
        out = self.scalar(r, 4, 5, {ALL})
        self.assertEqual(out["law"], (4, 5, ("exact", ALL)))
        self.assertEqual(out["direct"], {})

    def test_no_gate_dictionary_alias_in_open_mode(self):
        fast = Reader(panel(), ring())
        opaque = Reader(panel(), ring(), opaque=True)
        mask = fast.patterns[-1]
        trigger = {mask, mask ^ 1}
        self.assertEqual(self.scalar(fast, 1, 0, trigger)["law"][2][0], "exact")
        actual = self.scalar(opaque, 1, 0, trigger)["law"][2][1]
        self.assertEqual(actual.bit_count(), 2)


if __name__ == "__main__":
    unittest.main()
