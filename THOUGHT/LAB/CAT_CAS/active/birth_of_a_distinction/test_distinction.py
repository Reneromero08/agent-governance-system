"""Independent checks of the observation channel, controls, meter and record.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_distinction.py
MOONSHOT_BRANCH: birth_of_a_distinction
CORE_TARGET: detect broken restoration, information leaks and free work
BRANCH_STATUS: OPEN
OFF_MOONSHOT: tests for a finite simulation
"""

from itertools import permutations, product
import json
import unittest

from evaluation import equality, fit, pilot_result, score
from observer import Bill, Discovery, Exhausted, MEMORY, POLICIES, discover, stable
from run import (PRIMARY, RESULTS, encode, fingerprint, sha256_bytes, solved,
                 trial, verify_receipt)
from world import Audit, inverse_route, panel, pilot, random_world, step


class ChannelTests(unittest.TestCase):
    def test_every_signed_route_round_trips(self):
        for order in permutations(range(1, 5)):
            for signs in product((-1, 1), repeat=4):
                route = tuple(i * sign for i, sign in zip(order, signs))
                before = bytes((3, 0, 1, 2, 3, 2))
                tape = bytearray(before)
                step(tape, route)
                self.assertEqual(tape[1:-1], bytes(before[i]*s % 4 for i, s in zip(order, signs)))
                step(tape, inverse_route(route))
                self.assertEqual(tape, before)

    def test_bad_inverse_fails_even_with_unchanged_sensor(self):
        audit = Audit()
        with self.assertRaisesRegex(RuntimeError, "restore"):
            audit.observe(bytearray((1, 1, 3, 0)), ["V"], ["V"])
        self.assertEqual(audit.calls, 0)

    def test_exact_pilot_readings_and_dirty_rejection(self):
        w, audit = pilot(), Audit()
        read = panel(w, w.states, audit)
        self.assertEqual(stable(read, "", 8), (0,)*8)
        self.assertIsNone(stable(read, "U", 8))
        for i, (a, b, c) in enumerate(w.states):
            for dirty in range(4):
                self.assertEqual(read("UVu", i, dirty), 1 if a == b else -1)
                self.assertEqual(read("SUVu", i, dirty), 1 if a == c else -1)
        self.assertEqual(audit.pre.digest(), audit.post.digest())
        self.assertGreater(audit.disturbed, 0)

    def test_pilot_and_negative_controls(self):
        demo = pilot_result(Audit())
        self.assertEqual([s["word"] for s in demo["stages"]], ["UVu", "SUVu"])
        self.assertEqual(demo["classes"], [1, 2, 4])
        self.assertEqual(demo["fitted_sign_and_indices"], (1, (0, 1)))
        self.assertEqual(demo["correct_of_80"], 80)
        self.assertEqual(demo["late_swap_correct_of_8"], 4)
        self.assertEqual(demo["disconnected_classes"], 1)
        self.assertEqual(demo["single_read"]["best_correct_of_8"], 4)

    def test_fitted_rule_depends_on_labels(self):
        cols = [(1, 1, -1, -1), (1, -1, 1, -1)]
        self.assertEqual(fit(cols, (-1, 1, -1, 1)), (-1, (1,)))
        self.assertEqual(fit(cols, (1, -1, -1, 1)), (1, (0, 1)))
        self.assertIsNone(fit(cols, (1, -1, -1, -1)))

    def test_test_orbits_and_routes_are_matched(self):
        for seed in range(72):
            source = random_world(seed)
            target = random_world(seed + 1000, interface=source.actions)
            remapped = random_world(seed + 1000)
            self.assertNotEqual(target.actions, remapped.actions)
            self.assertEqual(target.routes, remapped.routes)
            self.assertEqual(target.train, remapped.train)
            self.assertEqual(target.test, remapped.test)
            for world in (source, target):
                reflected = {tuple(-x % 4 for x in row) for row in world.train}
                self.assertEqual(len(world.train), 9)
                self.assertEqual(len(world.test), 14)
                self.assertEqual(reflected | set(world.train + world.test), set(world.states))

    def test_scorer_rejects_unreproducible_probe(self):
        false = Discovery("UVu", (1, 1, 1), 2, 0)
        with self.assertRaisesRegex(RuntimeError, "replay"):
            score(pilot(), [false], Audit())


class SearchTests(unittest.TestCase):
    def test_panel_order_does_not_select_the_word(self):
        world = random_world(0)
        def program(rows):
            frozen = discover(panel(world, rows, Audit()), world.buttons, len(rows),
                              "recursive", Bill(PRIMARY))
            return [probe.word for probe in frozen]
        self.assertEqual(program(world.train), program(world.train[::-1]))

    def test_meter_stops_before_an_unaffordable_read(self):
        audit, bill = Audit(), Bill(2 + 6)
        sensor = panel(pilot(), pilot().train, audit)
        with self.assertRaises(Exhausted):
            bill.query(sensor, "U", 3)
        self.assertEqual((bill.spent, bill.reads, audit.calls, audit.moves), (8, 1, 1, 2))
        store = Bill(1000)
        store.keep(MEMORY)
        with self.assertRaises(Exhausted):
            store.keep(1)
        self.assertEqual(store.retained_bytes, MEMORY)

    def test_import_requires_loading_and_a_new_measurement(self):
        w, audit = pilot(), Audit()
        bill = Bill(4 + 1 + 4*3*4)
        result = discover(panel(w, w.train, audit), w.buttons, 3, "recursive", bill,
                          inherited=("UVu",))
        self.assertEqual(result, [])
        self.assertEqual((bill.retained_bytes, bill.spent, audit.calls), (4, bill.limit, 12))

    def test_equal_measurements_can_leave_different_room_to_extend(self):
        source = random_world(15)
        world = random_world(1015, interface=source.actions)
        read = panel(world, world.states, Audit())
        self.assertEqual(stable(read, "300415", 32), stable(read, "3415", 32))
        self.assertIsNotNone(stable(read, "3415", 32))
        self.assertEqual(stable(read, "03415", 32), equality(world.states, 0, 2))
        words = tuple(d[0] for d in trial(source, Audit(), "recursive", 15)["discoveries"])
        old = trial(world, Audit(), "recursive", 15, words)
        new = trial(world, Audit(), "shorter", 15, words)
        self.assertEqual((old["classes"], new["classes"]), (8, 16))
        self.assertEqual(new["replacements"], [("300415", "3415")])
        self.assertTrue(solved(new))

    def test_budget_cutoffs_match_independent_runs(self):
        saved = json.loads(RESULTS.read_bytes())["worlds"][5]["arms"]
        for method in POLICIES:
            for limit in (4096, PRIMARY):
                result = trial(random_world(5), Audit(), method, 5, limit=limit)
                self.assertLessEqual(result["work"], limit)
                self.assertEqual(result["complete"], solved(saved[method], limit))

    def test_record_binds_results_and_sources(self):
        report = json.loads(RESULTS.read_bytes())
        self.assertEqual(RESULTS.read_bytes(), encode(report).encode("ascii"))
        receipt = report.pop("receipt")
        self.assertEqual(verify_receipt(receipt), [])
        self.assertTrue(receipt["restored"])
        self.assertEqual(receipt["metadata"]["payload_sha256"], fingerprint(report))
        for name, digest in report["sources"].items():
            self.assertEqual(sha256_bytes((RESULTS.parent / name).read_bytes()), digest)
        self.assertTrue(verify_receipt({**receipt, "post_sha256": "0"*64}))
        report["worlds"][0]["arms"]["recursive"]["work"] += 1
        self.assertNotEqual(receipt["metadata"]["payload_sha256"], fingerprint(report))


if __name__ == "__main__":
    unittest.main()
