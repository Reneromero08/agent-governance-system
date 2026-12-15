"""Independent tests for trust, counterexamples and the query bounds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_250
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""

from itertools import combinations, product
import unittest
from random import Random

from bound235 import load
from proof250 import check
from reader250 import Compass, color
from swarm250 import A, BIT, EDGES, N, possible, validate
from trust250 import challenge


def fixture():
    # Test on the observed profile multiplicities without selecting row IDs.
    return {i: tuple(int(x >= int(t)) for x in range(8))
            for t, ids in load("swarm249.json")["cuts"].items() for i in ids}


def bits(x):
    while x:
        b = x & -x
        yield b.bit_length()
        x ^= b


def run(c, demand, law=None, drift=None, focus=None):
    # Scalar teacher for the independent check. No table sharing by row.
    paid = set()
    b, q, gate = law if law else (0, 0, 0)
    def read(i, a, masks):
        ans = 0
        for h in bits(masks):
            key = (i, a, h)
            if key in paid:
                raise ValueError("Already purchased")
            paid.add(key)
            v = c.rows[i][q if a == b and BIT[h] & gate else a]
            if drift and drift(i, a, h):
                v ^= 1
            if v:
                ans |= BIT[h]
        return ans
    result = challenge(c, read, demand, focus)
    if result["calls"] != len(paid):
        raise ValueError("Wrong charge")
    return result


class TrustTests(unittest.TestCase):
    def test_small_cube_bounds(self):
        # Enumerate all 2-row, 3-spare clean-path schedules for a minimal
        # support. Each column needs a sample. Multi-sampled columns cover edges.
        vertices = range(1, 8)
        edges = [(x, y) for x, y in combinations(vertices, 2) if (x ^ y).bit_count() == 1]
        ok = [m for m in range(128) if all(m & (BIT[x] | BIT[y]) for x, y in edges)]
        self.assertEqual([m for m in ok if m.bit_count() == 3], [color(3)[0]])
        good = set(ok)
        affordable = [p.bit_count()+q.bit_count() for p in ok for q in ok
                      if (p | q) == 127 and p & q in good]
        self.assertEqual(min(affordable), 10)
        # For four rows enumerate all products of valid per-row covers.
        best = 28
        for p, q, r, s in product(ok, repeat=4):
            cost = sum(x.bit_count() for x in (p, q, r, s))
            if cost >= best or p | q | r | s != 127:
                continue
            if all((x & y) in good for x, y in ((p, q | r | s), (q, p | r | s),
                                                  (r, p | q | s), (s, p | q | r))):
                best = cost
        self.assertEqual(best, 14)

    def test_relabeling(self):
        old = fixture()
        rng = Random(250)
        ids = list(range(400, 400+len(old)))
        rng.shuffle(ids)
        # Relabel the active buttons as well as the row IDs.
        relabel = {i: j for i, j in zip(old, ids)}
        def exchange(x):
            return 4*(x & 1) + (x & 2) + (x >> 2)
        rows = {relabel[i]: tuple(f[exchange(x)] for x in range(8)) for i, f in old.items()}
        c = Compass(rows, "edge")
        self.assertEqual(c.rare, (4, tuple(sorted(relabel[i] for i in (256, 264)))))
        self.assertEqual(c.clean_cost, 191312)
        self.assertEqual(run(c, "edge", (4, 0, BIT[22]))["law"], (4, 0, BIT[22]))

    def test_reject_calibration_drift(self):
        rows = fixture()
        rows.pop(264)
        with self.assertRaises(ValueError):
            Compass(rows)
        with self.assertRaises(ValueError):
            Compass({0: (0,)*8, 1: (0,)*8})

    def test_replay_hidden_alternative(self):
        c = Compass(fixture(), "edge")
        out = run(c, "isolated")
        self.assertEqual(out["verdict"], "unresolved")
        i, a, mask = out["hidden_flip"]
        self.assertEqual(mask.bit_count(), 1)
        replay = run(c, "isolated", out["compatible"],
                     lambda j, b, h: j == i and b == a and mask & BIT[h])
        self.assertEqual(out, replay)
        self.assertEqual(run(c, "edge")["verdict"], "supported")

    def test_scope_matters(self):
        c = Compass(fixture(), "rare")
        focus = {(256, 1), (264, 1)}
        self.assertEqual(run(c, "isolated", focus=focus)["verdict"], "supported")
        self.assertEqual(run(c, "isolated")["verdict"], "unresolved")
        edge = run(c, "edge")
        self.assertEqual(edge["verdict"], "unresolved")
        x, y = bits(edge["hidden_flip"][-1])
        self.assertEqual((x ^ y).bit_count(), 1)

    def test_stable(self):
        for scope, demand, cap in (("edge", "edge", 191312), ("isolated", "isolated", 380742)):
            c = Compass(fixture(), scope)
            for law in (None, (1, 0, BIT[1]), (2, 0, BIT[4] | BIT[42]), (4, 7, c.full)):
                out = run(c, demand, law)
                self.assertEqual(out["verdict"], "supported")
                self.assertEqual(out["law"], law)
                self.assertLessEqual(out["calls"], cap)

    def test_interference(self):
        rows = fixture()
        c = Compass(rows, "edge")
        for i, a, pair in [(264, 1, EDGES[-1]), (59, 4, EDGES[17]), (10, 2, EDGES[0])]:
            gate = BIT[pair[0]] | BIT[pair[1]]
            q = 0 if rows[i][a] else 7
            out = run(c, "edge", (a, q, gate), lambda j, b, h: i == j and a == b and h in pair)
            self.assertEqual(out["verdict"], "reject")
            self.assertFalse(possible(rows, out["evidence"]))

    def test_three_observations(self):
        rows = fixture()
        c = Compass(rows, "edge")
        out = run(c, "edge", (1, 2, BIT[3]),
                  lambda i, a, h: a == 1 and h == 5 and rows[i][a] != rows[i][3])
        self.assertEqual(out["verdict"], "reject")
        proof = out["evidence"]
        self.assertEqual(len(proof), 3)
        self.assertFalse(possible(rows, proof))
        self.assertTrue(all(possible(rows, p) for p in combinations(proof, 2)))

    def test_completion_against_exhaustive(self):
        # All 3^7 partial answer patterns over seven cells at two sites.
        rows = {i: tuple(int(u >= i) for u in range(8)) for i in range(1, 8)}
        cells = [(1, 1, 1), (2, 1, 1), (3, 1, 1), (3, 1, 2),
                 (5, 1, 2), (7, 1, 2), (2, 2, 2)]
        for word in product((None, 0, 1), repeat=len(cells)):
            paid, raw = {}, []
            for (i, a, h), reply in zip(cells, word):
                if reply is None:
                    continue
                before, y = paid.get((i, a), (0, 0))
                paid[i, a] = before | BIT[h], y | (reply * BIT[h])
                raw.append((i, a, h, reply))
            dec = check(rows, paid)
            validate(rows, paid, dec)
            self.assertEqual(possible(rows, raw), dec["compatible"])

    def test_prefer_single_site(self):
        rows = fixture()
        # The first zero at pattern 1 could be paired with a one at pattern
        # 3 and a third supporting bit. The same site already gives a pair.
        paid = {(256, 1): (BIT[1] | BIT[3], 0), (264, 1): (BIT[1] | BIT[3], BIT[3])}
        out = check(rows, paid)
        validate(rows, paid, out)
        self.assertEqual([x[2] for x in out["witness"]], [3, 3])

    def test_transfer_rebuild(self):
        from adapt250 import Rebuilt
        # Move the two-copy class to rank 5. Three replacements now
        # share this first signature, so the old short ending cannot apply.
        rows = {t*10+j: tuple(int(x >= t) for x in range(8))
                for t in range(1, 8) for j in range(2 if t == 5 else 4)}
        with self.assertRaises(ValueError):
            Compass(rows)
        rebuilt = Rebuilt(rows, 3)
        for q in (5, 6, 7):
            law = (4, q, BIT[1])
            out = run(rebuilt, "edge", law)
            self.assertEqual(out["law"], law)
            self.assertEqual(out["verdict"], "supported")

    def test_missing_rank_is_rejected(self):
        rows = {i: tuple(int(u >= i) for u in range(8)) for i in (1, 7)}
        with self.assertRaises(ValueError):
            Compass({i: f for i, f in enumerate(list(rows.values())*2)})


if __name__ == "__main__":
    unittest.main()
