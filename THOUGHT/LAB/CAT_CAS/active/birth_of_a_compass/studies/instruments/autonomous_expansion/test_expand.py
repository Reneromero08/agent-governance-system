"""Cross-check the grouped screen, disjoint comparisons, conditional tests and reported costs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_expand
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing when to widen the time search using paid observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from collections import Counter
from fractions import Fraction
from itertools import product
import json
import unittest

import numpy as np

from expand import RECORDS, RESULT, digest
from range_policy import (GATE, VERIFY, LOOKS, Challenge, View, blocks, decide, first_hit,
                          group_limit, groups, matches, median_word, packed, shorter_limit,
                          starts, verify_candidate, winner)
from range_world import (COUNT, PANELS, Panel, audit_offset, events, setup, signs)
from work import EXTRA, adaptive_path


class TestExpansion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(RESULT.read_bytes())
        cls.rows = list(map(json.loads, RECORDS.read_bytes().splitlines()))

    def test_panels(self):
        self.assertEqual(len(self.rows), COUNT)
        self.assertEqual(digest(RECORDS), self.data["records_sha256"])
        self.assertEqual({(r["base"], r["k"]) for r in self.rows}, set(product(range(1, 129), range(8))))
        self.assertEqual(sum(r["changing"] for r in self.rows), 512)
        self.assertTrue(all(r["valid"] and r["correct_roles"] for r in self.rows))
        for name in PANELS:
            self.assertEqual(len({r["panels"][name]["trace"] for r in self.rows}), COUNT)

    def test_gates_against_scalar(self):
        for b in (1, 2):
            self.assertEqual(len(groups(b)), 43)
            self.assertEqual({j-i for j in groups(b) for i in range(3)},
                             set(range(b*128+1, (b+1)*128+1)))
        rng = np.random.default_rng(76853)
        trace = [(int(x), int(y)) for x, y in zip(rng.integers(8, size=512), rng.integers(2, size=512))]
        for h, z in enumerate(packed(trace)):
            bits = [y ^ ((x & h).bit_count() % 2) for x, y in trace]
            for end in groups(1)+groups(2):
                true = sum(bits[t] == (sum(bits[t-end:t-end+3]) >= 2) for t in range(end, 512))
                self.assertEqual(matches(z, median_word(z), 512, end), true)
        for m in range(1, 1537):
            for r in (group_limit(m)-1, group_limit(m)):
                if 0 <= r <= m:
                    self.assertEqual(r >= group_limit(m), 5**r * 3**(m-r) >= GATE * 4**m)
        self.assertEqual(first_hit(8, lambda _: False), 9)

    def test_all_challenge_masks(self):
        # Check all 73,920 (proposal, shorter-or-equal) masks, including
        # their block boundaries, pair counts and non-overlap.
        for j in range(1, 385):
            length = 2*j*blocks(j)
            for u in range(1, j+1):
                mask = starts(j, u)
                self.assertEqual(mask & (mask << u), 0)
                self.assertLessEqual((mask << u).bit_length(), length)
                full, remainder = divmod(2*j, 2*u)
                self.assertEqual(mask.bit_count(), blocks(j)*(full*u+max(0, remainder-u)))
                if j in (1, 7, 129, 256, 384):
                    for t in range(2*j):
                        self.assertEqual((mask >> t) & 1, int(t+u < 2*j and (t//u) % 2 == 0))
        for m in range(1, 1153):
            for r in (shorter_limit(m)-1, shorter_limit(m)):
                if 0 <= r <= m:
                    self.assertEqual(r >= shorter_limit(m), 5**m < VERIFY * 7**r * 3**(m-r))

    def test_larger_delay_fair_differences(self):
        # Exhaust all latent initial signs for each longer true delay.
        for j in range(1, 6):
            for d in range(j+1, 2*j+1):
                counts = Counter()
                for roots in product((0, 1), repeat=d):
                    word = tuple(roots[t] ^ roots[(t+j) % d] for t in range(j))
                    counts[word] += 1
                self.assertEqual(len(counts), 2**j)
                self.assertEqual(set(counts.values()), {2**(d-j)})
        self.assertEqual(Fraction(688, GATE)+Fraction(2, VERIFY), Fraction(1, 100))
        self.assertGreater((1 + Fraction(23, 25)**8 * Fraction(26, 32))/2, Fraction(7, 10))

    def test_noise_and_independent_blocks(self):
        for changing in (False, True):
            raw = np.random.default_rng(5).integers(32, size=(3, 258), dtype=np.uint8)
            for d in (1, 4, 129, 155, 260):
                output = []
                for block in raw:
                    lane = []
                    for t, bit in enumerate(block):
                        p = 1+2*((t//64) % 2) if changing else 2
                        lane.append(int(bit & 1) if t < d else lane[t-d] ^ int(bit < p))
                    output.extend(lane)
                self.assertEqual(signs(5, d, 258, 3, changing).tolist(), output)
            self.assertEqual(signs(5, 1536, 1536, 1, changing).tolist(),
                             signs(5, None, 1536, 1, changing).tolist())
        offsets = sorted(audit_offset(0, b, i, h, j)
                         for b, i, h, j in product(range(4), range(2), range(8), range(1, 385)))
        self.assertTrue(all(a+2 < b for a, b in zip(offsets, offsets[1:])))
        self.assertLess(offsets[-1]+2, audit_offset(1, 0, 0, 0, 1))

    def test_challenge_falsifiers(self):
        # A constant residual passes the long comparison, and immediately
        # fails the shorter-lag checks for a claim of lag 7.
        for j in (1, 7):
            trace = [(0, 0)] * (blocks(j)*2*j)
            answer = verify_candidate((0, j), trace)
            self.assertEqual(answer.accepted, j == 1)
            self.assertEqual(answer.competitors, j-1)
        with self.assertRaises(ValueError):
            verify_candidate((0, 7), [(0, 0)])
        self.assertIsNone(winner([(10, 1, 5), (10, 0, 7)], []))

    def test_correction_of_a_multiple(self):
        meta, tape, _ = setup(3)
        row = self.rows[3]["panels"]["middle"]["adaptive"]
        self.assertEqual(row["choice"], [3, 129])
        self.assertEqual([s["added"] for s in row["steps"]], [[], [2], [1]])
        for attempt, j in enumerate((258, 129)):
            offset = audit_offset(3, 1, attempt, 3, j)
            xs = tape.random(offset, 2*j*blocks(j))
            ys = events(tape, offset+1, 129, 2*j, blocks(j), meta["changing"])
            trace = tape.read(3, xs, ys)
            step = row["steps"][attempt+1]
            self.assertEqual(step["proposal"], [3, j])
            self.assertEqual(step["audit"], list(verify_candidate((3, j), trace)))
            if j == 258:
                # An independent scalar comparison of all shorter periods.
                z = [y ^ ((x & 3).bit_count() % 2) for x, y in trace]
                remaining = []
                for u in range(1, j):
                    indices = [b+t for b in range(0, len(z), 2*j)
                               for t in range(2*j-u) if t//u % 2 == 0]
                    r = sum(z[t] == z[t+u] for t in indices)
                    if r >= shorter_limit(len(indices)):
                        remaining.append((u, r, len(indices)))
                self.assertEqual(remaining, [(129, 558, 774)])

    def test_no_unpurchased_band_and_second_attempt(self):
        calls = []
        class Fake:
            cost = 42
            def __init__(self, n):
                self.n = n
            def proposals(self, b):
                calls.append((self.n, "individual", b))
                return [(2, 5, 300), (1, 5, 301)] if b == 2 else []
            def group_passes(self, b):
                calls.append((self.n, "coarse", b))
                return int(b == 2)
        result = decide("adaptive", Fake, lambda i, p: Challenge(bool(i), 1, 1, 1, 0, 0, 0))
        self.assertEqual(result["choice"], (5, 301))
        self.assertEqual(result["refusals"], 1)
        self.assertEqual(calls, [(512, "individual", 0), (512, "coarse", 1), (512, "coarse", 2),
                                 (512, "individual", 2), (1024, "individual", 0), (1024, "individual", 2)])

    def test_rebuild_samples(self):
        for i in (0, 515, 1023):
            meta, tape, _ = setup(i)
            for band, name in enumerate(PANELS):
                panel = Panel(meta, tape, band)
                recorded = self.rows[i]["panels"][name]
                v = panel.measure()
                self.assertEqual(json.loads(json.dumps(v["policies"]["adaptive"])), recorded["adaptive"])
                self.assertEqual(v["validation"], recorded["validation"])
                for n in LOOKS:
                    self.assertEqual(panel.buy(n).words, View(panel.trace[:n]).words)
            self.assertEqual(tape.start, tape.banks)

    def test_joint_counts_and_costs(self):
        extra = json.loads(EXTRA.read_bytes())
        self.assertEqual(extra["primary_sha256"], digest(RESULT))
        for b, name in enumerate(PANELS):
            rows = [row["panels"][name] for row in self.rows]
            paths = [r["adaptive"] for r in rows]
            s = self.data["summary"][name]["adaptive"]
            self.assertEqual(s["expanded"], sum(len(p["bands"]) > 1 for p in paths))
            self.assertEqual(extra["reuse"][name]["adaptive"], sum(map(adaptive_path, paths)))
            self.assertEqual(s["total"]["word_passes"],
                             sum(p["exact"]+p["grouped"]+p["audit_words"] for p in paths))
            for k in ("discovery", "read_cost", "audit_reads"):
                self.assertEqual(s["total"][k], sum(p[k] for p in paths))
            for row, path in zip(self.rows, paths, strict=True):
                self.assertLessEqual(path["refusals"], 2)
                if path["choice"]:
                    self.assertLess(b, 3)
                    self.assertEqual(path["choice"], [row["k"], row["base"]+128*b])
            if b < 3:
                vals = [r["validation"] for r in rows if r["validation"]]
                for k in ("chosen", "one", "pairs", "cost"):
                    self.assertEqual(self.data["validation"][name][k], sum(v[k] for v in vals))


if __name__ == "__main__":
    unittest.main()
