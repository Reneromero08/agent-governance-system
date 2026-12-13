"""Check the finite alphabet, likelihoods, log test, clock controls and independent runs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_confidence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 stop on transferable evidence when sensor reliability changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic three-action cube with a noisy cyclic calibration channel
"""
from itertools import combinations
from random import Random
import unittest

import numpy as np

from sensor import (ALL, ARMS, BLOCK, HOME, LIMIT, N, NO, READINGS, digest, draw, observe,
                    packets, panel, public, read, ticket_audit, universe, votes)
import audit_accounts
import collect
import fresh
import proof_trust
import reserve
import wagers


class ConfidenceTest(unittest.TestCase):
    def test_flat(self):
        self.assertEqual(ticket_audit(), 8844)
        r = Random(2026)
        for _ in range(10):
            d, u = r.sample(range(12), 12), r.randrange(12)
            for v in READINGS[u]:
                count = sum(draw(d, u, k, z < 4) == v for z in range(11) for k in range(67))
                self.assertEqual(count, 67)

    def test_relative_tags(self):
        tape, _, _ = panel(2)
        other = [[u, (z+5) % 11, (a+2) % 11, v, w] for u, z, a, v, w in tape]
        for k in ARMS:
            self.assertEqual(observe(tape, k), observe(other, k))
        clock = observe(tape, "clock")
        self.assertEqual([x[::2] for x in clock], [x[::2] for x in observe(tape, "erased")])
        self.assertEqual(clock[:64], observe(tape, "shift")[:64])
        r = Random(2)
        for _ in range(12):
            key = r.sample(range(11), 11)
            self.assertEqual(fresh.canonical(clock), fresh.canonical([(u, key[z], v) for u, z, v in clock]))

    def test_floor(self):
        for a, b, v in wagers.weights()[1]:
            self.assertEqual(audit_accounts.floor_log(a, b), v)
        for n, k in [(100, wagers.THRESHOLD), (500, reserve.FIVE)]:
            self.assertTrue((1 << (k-1)) < n**wagers.SCALE < 1 << k)

    def test_all_conditional_bets(self):
        # Literal grouping for every 4-of-11 proposal and tested set.
        flags, _, _ = wagers.neighborhoods()
        lut, _ = wagers.weights()
        scale = {(a, b): k for a, b, k in lut_rows()}
        for mode in (0, 1):
            for i, bits in enumerate(flags):
                q = np.array([(15 if mode else 1) if b else (1 if mode else 9) for b in bits])
                for group in (flags, 1-flags):
                    mass = group @ q
                    size = int(group[0].sum())
                    expected = np.zeros((330, 11), dtype=np.int16)
                    for d in np.unique(mass).tolist():
                        expected[mass == d] = [scale[size*int(x), d] for x in q]
                    selection = group.astype(bool)
                    self.assertTrue(np.array_equal(expected[selection], lut[mode, i].T[selection]))

    def test_grid_likelihood_and_offer(self):
        # Sum likelihoods as products over individual draws for all
        # 1,663,200 pairs of origin and map. Four draws fit int64.
        stream = observe(panel(0)[0], "clock")[:4]
        row = packets()[0]
        buy = votes(row["menus"], row["offer"])
        a, sizes = phase_statistics(stream)
        p = wagers.prior(row, buy)
        z0, d0, counts = wagers.fit(a, sizes, p)
        weights = universe()[0][:, row["offer"]]
        prior = np.asarray(row["once"], dtype=np.int64)[weights]
        mask = np.unpackbits(np.frombuffer(buy.to_bytes(N//8, "little"), dtype=np.uint8),
                             bitorder="little").astype(bool)
        self.assertLess(int(prior.max())*N*11*15**4, 2**63)
        sums = [0, 0]
        best = (-1, 0, 0)
        for origin in range(11):
            likelihood = np.ones(N, dtype=np.int64)
            for u, z, v in stream:
                hits = wagers.neighborhoods()[2][u, v]
                likelihood *= np.where(hits, 15, 1) if (z-origin) % 11 < 4 else np.where(hits, 1, 9)
            d = int(likelihood.argmax())
            best = max(best, (int(likelihood[d]), -origin, -d))
            for side in (0, 1):
                sums[side] += int((likelihood*prior)[mask == side].sum())
        self.assertEqual((z0, d0, counts), (-best[1], -best[2], sums))

    def test_unordered_fit(self):
        stream = fresh.canonical(observe(panel(70)[0], "clock")[:64])
        hits, sizes = phase_statistics(stream)
        selected, d = reserve.labels(hits, sizes)
        # Exhaust all 330 assignments for a spread of candidate charts
        # and the fitted one using exact integer likelihoods.
        best = None
        for j in [d, 0, 47, 8456, 77113, N-1]:
            def key(tags):
                a = sum(int(hits[z, j]) for z in tags)
                b = sum(int(sizes[z]-hits[z, j]) for z in range(11) if z not in tags)
                return 15**a*9**b
            tags = max(combinations(range(11), 4), key=key)
            if j == d:
                self.assertEqual(selected, list(tags))
                best = key(tags)
            self.assertLessEqual(key(tags), best)

    def test_fresh_observations(self):
        rows = read("fresh.json")["cases"]
        self.assertEqual([(tuple(x["prefix"]), x["edge"], x["truth"]) for x in rows],
                         list(fresh.generate()))
        self.assertEqual(len(set(x["loan"]["measured"] for x in rows)), 240)
        for i in (0, 15, 191, 213):
            streams, meta = fresh.streams(i, rows[i])
            s = meta["split"]
            self.assertEqual(streams["clock"][:s], streams["shift"][:s])
            self.assertEqual(fresh.canonical(streams["clock"]), fresh.canonical(streams["recode"]))

    def test_information_boundary(self):
        reader = wagers.Reader(public(packets()[1]))
        with self.assertRaises(ValueError):
            reader.see(0)
        self.assertEqual(reader.predict(0, 0), [1]*11)
        with self.assertRaises(ValueError):
            reader.predict(1, 0)
        self.assertEqual(set(reader.row), {"offer", "menus", "once", "twice", "mass"})

    def test_two_implementations(self):
        data = collect.records()
        for i, arm in ((184, "clock"), (57, "erased"), (145, "shift")):
            row = packets()[i]
            views = observe(panel(i)[0], arm)
            first = data[i][arm]
            books, single, _ = reserve.compare(public(row), views, False)
            self.assertEqual(single.record, first["releases"])
            self.assertEqual([x[3] for x in books], first["accounts"])
            self.assertEqual(reserve.evaluate(row, single)["eliminations"], first["eliminations"])

    def test_coherent_control(self):
        rows = read("misreport.json")["same_offer_opposites"]
        self.assertEqual(len(rows), 92)
        table, corners = universe()
        for item in rows:
            a, b, u = item["before"], item["after"], item["offer"]
            self.assertNotEqual(corners[a], corners[b])
            self.assertEqual(table[a, u], table[b, u])
            self.assertLess(item["margin"]*item["other"], 0)

    def test_failures_are_retained(self):
        previous = collect.records()
        self.assertEqual(previous[184]["clock"]["errors"], ["forecast", "map"])
        current = reserve.records()
        self.assertEqual(current[213]["shift"]["reserve"]["wrong"], ["map"])
        self.assertEqual(current[191]["unordered"]["first"]["wrong"], ["forecast", "map"])
        self.assertEqual(current[191]["unordered"]["first"]["releases"]["empty"], 98)

    def test_lean_guard(self):
        with self.assertRaises(ValueError):
            proof_trust.dependencies("'Trust.flat' depends on axioms: [sorryAx]")
        with self.assertRaises(ValueError):
            proof_trust.dependencies("'Trust.flat' does not depend on any axioms")


def lut_rows():
    return wagers.weights()[1]


def phase_statistics(items):
    a = np.zeros((11, N), dtype=np.uint8)
    sizes = np.zeros(11, dtype=np.int16)
    for u, z, v in items:
        a[z] += wagers.neighborhoods()[2][u, v]
        sizes[z] += 1
    return a, sizes
