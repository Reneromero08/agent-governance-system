"""Audit the anonymous readings, phase update, message constraints and generated branches.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_phase.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test relative phase updates and transfer of uncertain evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous readings on the three-action cube
"""
from itertools import product
from random import Random
import unittest

from basis import (BOXES, EDGES, HOME, MASKS, challenges, check, exact,
                   family, read)
from book import atlas, digits, frame, pack
from forecasts import project
from generate import branches, generate, mass, sample
from incidence import MATCH, from_repeats, register
from phase_proof import bind, dependencies
from rays import emit, split
from relay import experiments


class PhaseTest(unittest.TestCase):
    def test_local_graphs(self):
        a, b, mappings, _, frames, loans, stars = register()
        self.assertEqual((len(mappings), len(frames)), (48, 48))
        self.assertEqual(len({f[2] for f in frames}), 48)
        self.assertTrue(all(len(triple) == 3 for triple in stars))
        self.assertTrue(all(receipt["before"] == receipt["after"] for receipt in loans))
        self.assertTrue(all(set(h+(e,)).isdisjoint(MATCH) for h, e in experiments()[:6]))
        self.assertEqual(sum(read("incidence.json")["two"].values()), 66*48)
        import numpy as np
        with self.assertRaises(ValueError):
            from_repeats(np.ones((12, 12)))

    def test_quarter_turns(self):
        for turn in (1, 3):
            for a, b in product(range(2), repeat=2):
                x, y = split((a, b), turn)
                self.assertEqual(x*x+y*y, 2-a-b)
        self.assertEqual(split((0, 0), 2), (0, 0))
        self.assertEqual(split((0, 0), 0), (2, 0))

    def test_origin_and_reference(self):
        for h, _ in experiments():
            counts, rays = emit(tuple(EDGES), h)
            self.assertEqual(counts, exact(h))
            for shift in range(8):
                drift = tuple((shift+3*i)%8 for i in range(len(h)))
                self.assertEqual(emit(tuple(EDGES), h, drift), (counts, rays))
            self.assertNotEqual(counts, emit(tuple(EDGES), h, wrong_ref=True)[0])

    def test_phase_dynamics(self):
        rng = Random(792313)
        for t in range(20):
            for _ in range(16):
                h = tuple(rng.randrange(12) for _ in range(t))
                reverse = tuple((b, a) for a, b in EDGES)
                self.assertEqual(exact(h), emit(reverse, h)[0])
                self.assertEqual(exact(h), emit(tuple(EDGES), h)[0])

    def test_lost_turns(self):
        rec = read("loop.json")
        self.assertEqual((rec["compared"], rec["strict_reachable"]), (792, 72))
        w = rec["witness"]
        pa, pb = [tuple(w[x]["prefix"]) for x in ("a", "b")]
        self.assertEqual(family(pa), family(pb))
        self.assertEqual(emit(tuple(EDGES), pa)[1], emit(tuple(EDGES), pb)[1])
        self.assertNotEqual(exact(pa), exact(pb))
        self.assertTrue(all(p["take"] < p["wait"] for x in ("a", "b") for p in w[x]["earlier"]))

    def test_incomplete_summaries(self):
        a, b, c, d = challenges()
        self.assertEqual(set(a), set(b))
        def touches(h):
            return [sum(v in EDGES[e] for e in h) for v in range(8)]
        self.assertEqual(touches(c), touches(d))
        self.assertNotEqual(family(c), family(d))
        rows = read("relay.json")["experiments"]
        for i in (0, 2, 4, 6):
            self.assertEqual(rows[i]["offer"], rows[i+1]["offer"])
            self.assertNotEqual(rows[i]["action"], rows[i+1]["action"])
            self.assertNotEqual(rows[i]["packet"], rows[i+1]["packet"])

    def test_basis_on_all_supports(self):
        seen = set()
        for h in MASKS:
            s, p = family(h), exact(h)
            self.assertEqual(digits(s, pack(s, p), len(h)), p)
            self.assertLessEqual(len(frame(s)[0]), 6)
            seen.add(s)
        self.assertEqual(len(seen), 3518)

    def test_repeated_forecast(self):
        data = read("forecasts.json")["witness"]["histories"]
        a, b = [project(exact(tuple(r["prefix"]))) for r in data]
        self.assertEqual(a["mass"], b["mass"])
        self.assertEqual(a["partial"], b["partial"])
        self.assertEqual(a["full"], b["full"])
        self.assertNotEqual(a["repeat"], b["repeat"])
        for row in data:
            self.assertTrue(all(x["take"] < x["wait"] for x in row["waits"]))

    def test_controls(self):
        rows = read("relay.json")["experiments"]
        self.assertEqual(sum(x["changed_current"] for x in rows[:4]), 288)
        self.assertEqual(sum(x["wrong_maps"] for x in rows[:4]), 576)
        self.assertEqual(sum(sum(x["outcomes"].values()) for x in rows[:4]), 8544)
        self.assertEqual(sum(sum(x["outcomes"].values()) for x in rows), 14208)
        self.assertEqual(sum(w["redraw_errors"] for w, _ in read("generation.json")["comparisons"]), 96)
        self.assertEqual(read("generation.json")["public"], 30882)

    def test_passive_draws(self):
        for h, _ in experiments():
            p = exact(h)
            law = generate(None, len(h), p, False, depth=2)
            self.assertEqual(len(law), 144)
            for (e, _), (f, _) in law:
                self.assertEqual(law[((e,-1),(f,-1))], mass(exact(h+(e,f))))
            with self.assertRaises(ValueError):
                sample(None, len(h), p, False, 2, sum(law.values()))

    def test_purchased_endpoint(self):
        class BuyAll:
            def choices(self, t, s):
                return 4095
        p = exact((0, 0, 1, 2))
        children = list(branches(BuyAll(), 4, p, True))
        self.assertEqual(sum(mass(s) for _, s, _ in children), mass(p)*12)
        for (_, v), after, keep in children:
            self.assertFalse(keep)
            self.assertEqual(after, tuple(x if v in w else -1 for w, x in zip(BOXES, p)))

    def test_bindings(self):
        src = (HOME/"Phase.lean").read_text()
        bind(src)
        with self.assertRaises(ValueError):
            bind(src.replace("19873374631850", "19873374631851"))
        with self.assertRaises(ValueError):
            dependencies("Repeat", "'Repeat.polynomial' depends on axioms: [sorryAx]")


def audit_book():
    db = atlas()
    rng = Random(792314)
    n = 0
    for t, size in enumerate(db.sizes):
        width = db.width(t)
        for address in (0, size-1, *(rng.randrange(size) for _ in range(50))):
            word = address.to_bytes(width, "little")
            state = db.open(t, word)
            check(db.send(t, state) == word, "Round trip")
            n += 1
        try:
            db.open(t, bytes(width+1))
        except ValueError:
            continue
        raise ValueError("Accepted oversized packet")
    check(n == 1040, "Incomplete round trips")
    print("Posterior round trips", n, flush=True)
