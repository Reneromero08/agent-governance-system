"""Check response equivalence, distance and disjoint voting independently.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_reference.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify what remains observable when the reference moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact pulse model on shifted primitive sums
OFF-FRAME: calibration study of information retained by shifted instruments
"""
from collections import defaultdict, deque
from itertools import combinations, permutations, product
import json
from math import comb, factorial, gcd
import unittest

import align
import counterpart
import edge
import lab
import observer
import votes


def swapped(seq, a, b):
    tmp = list(seq)
    tmp[a], tmp[b] = tmp[b], tmp[a]
    return tuple(tmp)


class Charts(unittest.TestCase):
    def test_complete_joint_families(self):
        """Group actual worlds by answers to every word up to length three."""
        for m in (2, 3, 4, 5):
            periods = (2, 4) if m == 4 else (m,)
            words = [w for k in (1, 2, 3) for w in product(range(m), repeat=k)]
            buckets = defaultdict(set)
            for law in permutations(range(m)):
                sums = [sum(law[j] for j in w) % m for w in words]
                observations = [bytes(t == q for t in sums) for q in range(m)]
                for i, j in product(range(m), repeat=2):
                    buckets[observations[i], observations[j]].add((i, j))

            def depth(x):
                return sum(x % p == 0 for p in periods)

            for states in buckets.values():
                for r, d in states:
                    for z in range(m):
                        axis = observer.local_family(m, len(periods), z, r, d)
                        self.assertEqual(set(axis.joint), {(depth(z-a), depth(z-b)) for a, b in states})
                        self.assertEqual({axis.relative}, {depth(a-b) for a, b in states})

    def test_acquire_all_charts(self):
        for m in range(2, 7):
            for law in permutations(range(m)):
                for r in range(m):
                    q = (r, (r+1) % m)
                    chart = align.chart(m, lambda side, w: int(sum(law[j] for j in w) % m == q[side]))
                    generator = law[chart.effects.index(1)]
                    self.assertEqual(gcd(generator, m), 1)
                    self.assertEqual(tuple(x*generator % m for x in chart.effects), law)
                    self.assertEqual((chart.root*generator % m, chart.task*generator % m), q)

    def test_permutation_distances(self):
        for m in range(2, 8):
            base = tuple(reversed(range(m)))
            queue, dist = deque([base]), {base: 0}
            while queue:
                row = queue.popleft()
                for i, j in combinations(range(m), 2):
                    goal = swapped(row, i, j)
                    if goal not in dist:
                        queue.append(goal)
                        dist[goal] = dist[row]+1
            self.assertEqual(len(dist), factorial(m))
            for row, cost in dist.items():
                self.assertEqual(align.distance(base, row), cost)
                self.assertEqual(len(tuple(counterpart.swaps(base, row))), cost)
            for u, delta in align.scales(m):
                a, b, x, y = counterpart.split(base, u)
                self.assertEqual((x, y), (dist[a], dist[b]))
                self.assertEqual(delta, x+y)
                self.assertEqual(tuple(u*t % m for t in a), b)


class Votes(unittest.TestCase):
    def test_each_single_swap(self):
        checks = 0
        for m in range(5, 13):
            pre = tuple(reversed(range(m)))
            for p in range(2, m+1):
                if m % p:
                    continue
                signal = [int(t % p != 0) for t in range(m)]
                for z in range(m):
                    test = votes.prepare(align.Chart(pre, z, None), signal, 1)
                    if test is None:
                        continue
                    for i, j in combinations(range(m), 2):
                        current = swapped(pre, i, j)
                        for q in range(m):
                            anchor = current.index(q)
                            prefix = (anchor,)*test.prefix
                            hits = sum(sum(current[t] for t in prefix+w) % m == q for w in test.words)
                            self.assertEqual(hits >= test.threshold, (z-q) % p == 0)
                            checks += 1
        self.assertGreater(checks, 50000)

    def test_reject_unsupported_requests(self):
        old = align.Chart(tuple(range(64)), 1, None)
        signal = tuple(int(t == 0) for t in range(64))
        self.assertIsNone(votes.prepare(old, signal, 8))
        with self.assertRaises(ValueError):
            votes.prepare(old, signal[:-1], 8)
        with self.assertRaises(ValueError):
            votes.prepare(old, [0, 1, 0, 0]*16, 8)
        self.assertIsNone(votes.read(None, None, align.Plan((), (), (), 7), 8, None))

    def test_all_midpoints_and_shorter_paths(self):
        """All subsets of at most eight odd complementary swaps, z=1."""
        odd = tuple((pow(x, -1, 64), x) for x in range(1, 64, 2))
        for count in range(9):
            checked = 0
            for choice in combinations(range(1, 32, 2), count):
                at = list(range(64))
                for x in choice:
                    at[x], at[x+32] = at[x+32], at[x]
                # Directly enumerate viable alternative coordinate systems.
                # Other than 1 and 33 all scales have distance above 16,
                # checked separately below.
                alt = tuple(33*x % 64 for x in at)
                self.assertEqual(align.distance(range(64), alt), 16-count)
                for q in (1, 33):
                    def fire(w):
                        return len(w)*at[w[0]] % 64 == q

                    result, label = edge.decide(odd, fire)
                    expected = {int(q == 1)}
                    if count == 8:
                        expected.add(int(33*q % 64 == 1))
                    self.assertEqual(set(result), expected)
                    self.assertEqual(label == "paired", count == 8)
                checked += 1
            self.assertEqual(checked, comb(16, count))
        self.assertEqual([(v, d) for v, d in align.scales(64) if d <= 16], [(1, 0), (33, 16)])

    def test_odd_ballots(self):
        for z, x in product(range(1, 64, 2), repeat=2):
            k = z*pow(x, -1, 64) % 64
            for q in (z, (z+32) % 64):
                outcomes = {(int(k*y % 64 == q), int((k+32)*y % 64 == q)): y
                            for y in range(64)}
                self.assertEqual(outcomes[1, 0], x if q == z else (x+32) % 64)
                self.assertEqual(outcomes[0, 1], (x+32) % 64 if q == z else x)
                self.assertNotIn((1, 1), outcomes)


class Evidence(unittest.TestCase):
    def test_saved_inputs(self):
        for name in ("families", "radius", "votes", "boundary", "verification"):
            saved = json.loads((lab.HERE/(name+".json")).read_bytes())
            self.assertEqual(lab.sources(saved["sources"]), saved["sources"])
            if name == "verification":
                self.assertEqual(saved["status"], "lean_kernel_verified")
                continue
            self.assertTrue(saved["primary"])
        radius = json.loads((lab.HERE/"radius.json").read_bytes())
        summary = json.loads((lab.HERE/"votes.json").read_bytes())
        for cost in summary["comparison"].values():
            self.assertEqual(cost["setup"], sum(record["archive"]["pulses"] +
                                                 record["costs"]["discovery"] for record in radius["devices"]))


if __name__ == "__main__":
    unittest.main()
