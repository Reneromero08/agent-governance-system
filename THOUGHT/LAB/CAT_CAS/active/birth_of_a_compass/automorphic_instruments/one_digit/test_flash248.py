"""Independent six-button truth table and evidence checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_flash248
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""
import unittest

import design248
import join248


FAMILIES = ("single", "xor", "ordered", "union")

# Monotone functions on three active bits, indexed by the three-bit code.
FUNCTIONS = (
    ("or", (0, 1, 1, 1, 1, 1, 1, 1)),
    ("and3", (0, 0, 0, 0, 0, 0, 0, 1)),
    ("majority", (0, 0, 0, 1, 0, 1, 1, 1)),
    ("projection0", (0, 1, 0, 1, 0, 1, 0, 1)),
)


def popcount(mask):
    return bin(mask).count("1")


def gate_single(bits, i):
    return bits[i]


def gate_xor(bits, i, j):
    return bits[i] != bits[j]


def gate_ordered(bits, i, j):
    return bits[i] and not bits[j]


def primary_gate(family):
    if family == "single":
        return lambda bits: gate_single(bits, 0)
    if family == "xor":
        return lambda bits: gate_xor(bits, 0, 2)
    if family == "ordered":
        return lambda bits: gate_ordered(bits, 2, 0)
    if family == "union":
        return lambda bits: gate_single(bits, 0)
    raise AssertionError("unknown family")


def expected_witness(readings):
    best = None
    for sender_a, mask_a, reply_a in readings:
        if reply_a != 1:
            continue
        for sender_b, mask_b, reply_b in readings:
            if reply_b != 0:
                continue
            if mask_a != mask_b and (mask_a & mask_b) == mask_a:
                candidate = (mask_a, mask_b, sender_a, sender_b)
                if best is None or candidate < best:
                    best = candidate
    return best


class TestDesign248(unittest.TestCase):
    def check_scripts(self, width, scripts):
        self.assertIsInstance(scripts, tuple)
        self.assertGreater(len(scripts), 0)
        all_masks = []
        for script in scripts:
            self.assertIsInstance(script, tuple)
            self.assertEqual(len(script), 3)
            self.assertEqual(len(set(script)), 3)
            for mask in script:
                self.assertIsInstance(mask, int)
                self.assertNotIsInstance(mask, bool)
                self.assertGreater(mask, 0)
                self.assertLess(mask, 1 << width)
            for i in range(3):
                for j in range(3):
                    if i != j:
                        self.assertNotEqual(script[i] & script[j], script[i])
            all_masks.extend(script)
        self.assertEqual(len(all_masks), len(set(all_masks)))

    def run_scenario(
        self,
        width,
        active,
        spares,
        scripts,
        f,
        target,
        replacement,
        gate,
        binding,
    ):
        active_sorted = tuple(sorted(active))
        self.assertEqual(
            spares,
            tuple(i for i in range(width) if i not in active_sorted),
        )
        singleton = 1 << target
        self.assertNotEqual(replacement, singleton)

        replies = []
        for mask in range(1 << width):
            code = 0
            for position, bit_index in enumerate(active_sorted):
                if mask & (1 << bit_index):
                    code |= 1 << position
            spare_bits = tuple(
                bool(mask & (1 << bit_index)) for bit_index in spares
            )
            if code == singleton and gate(spare_bits):
                code = replacement
            replies.append(f[code])

        # A contradiction exists iff some single-bit edge falls from 1 to 0.
        truth = False
        for mask in range(1 << width):
            if replies[mask] != 1:
                continue
            for bit_index in range(width):
                upper = mask | (1 << bit_index)
                if upper != mask and replies[upper] == 0:
                    truth = True
                    break
            if truth:
                break

        packets = []
        readings = []
        for observer, script in enumerate(scripts):
            observations = [(mask, replies[mask]) for mask in script]
            packets.append((binding, 0, observer, observations))
            for mask, reply in observations:
                readings.append((observer, mask, reply))

        result = join248.merge(width, packets)
        self.assertIsInstance(result, dict)
        self.assertEqual(result["paid"], len(readings))
        self.assertEqual(result["distinct"], len(readings))
        self.assertEqual(
            result["presses"],
            sum(popcount(mask) for _, mask, _ in readings),
        )
        self.assertEqual(result["local"], ())
        self.assertEqual(result["witness"], expected_witness(readings))
        self.assertEqual(result["witness"] is not None, truth)
        return truth

    def test_public_shape_and_width_range(self):
        for width in range(6, 15):
            for family in FAMILIES:
                scripts = design248.design(width, (0, 2, width - 1), family)
                self.check_scripts(width, scripts)

    def test_design_pooled_truth_width6(self):
        width = 6
        active = (0, 2, 5)
        spares = (1, 3, 4)
        scripts_by_family = {}
        for family in FAMILIES:
            scripts = design248.design(width, active, family)
            self.check_scripts(width, scripts)
            scripts_by_family[family] = scripts

        replacements = (0, 2, 3, 4, 5, 6, 7)
        changed = {
            (f[1], f[replacement])
            for _, f in FUNCTIONS
            for replacement in replacements
        }
        self.assertIn((0, 1), changed)
        self.assertIn((1, 0), changed)

        seen_true = False
        seen_false = False
        for family in FAMILIES:
            gate = primary_gate(family)
            scripts = scripts_by_family[family]
            for function_name, f in FUNCTIONS:
                for replacement in replacements:
                    truth = self.run_scenario(
                        width,
                        active,
                        spares,
                        scripts,
                        f,
                        0,
                        replacement,
                        gate,
                        "layout-{}/{}/{}/epoch-{}".format(
                            active, family, function_name, replacement
                        ),
                    )
                    seen_true = seen_true or truth
                    seen_false = seen_false or not truth

        self.assertTrue(seen_true)
        self.assertTrue(seen_false)

        # Exercise the other two altered-singleton positions, loss and gain.
        for family in FAMILIES:
            gate = primary_gate(family)
            scripts = scripts_by_family[family]
            for target in (1, 2):
                self.run_scenario(
                    width,
                    active,
                    spares,
                    scripts,
                    FUNCTIONS[0][1],
                    target,
                    0,
                    gate,
                    "layout-{}/{}/loss-target-{}".format(
                        active, family, target
                    ),
                )
                self.run_scenario(
                    width,
                    active,
                    spares,
                    scripts,
                    FUNCTIONS[1][1],
                    target,
                    7,
                    gate,
                    "layout-{}/{}/gain-target-{}".format(
                        active, family, target
                    ),
                )

        # Cover every remaining single, xor, and directed ordered gate pair.
        extras = [
            ("single", lambda bits: gate_single(bits, 1)),
            ("single", lambda bits: gate_single(bits, 2)),
            ("xor", lambda bits: gate_xor(bits, 0, 1)),
            ("xor", lambda bits: gate_xor(bits, 1, 2)),
            ("ordered", lambda bits: gate_ordered(bits, 0, 1)),
            ("ordered", lambda bits: gate_ordered(bits, 0, 2)),
            ("ordered", lambda bits: gate_ordered(bits, 1, 0)),
            ("ordered", lambda bits: gate_ordered(bits, 1, 2)),
            ("ordered", lambda bits: gate_ordered(bits, 2, 1)),
            ("union", lambda bits: gate_xor(bits, 1, 2)),
            ("union", lambda bits: gate_ordered(bits, 1, 2)),
        ]
        for index, (family, gate) in enumerate(extras):
            self.run_scenario(
                width,
                active,
                spares,
                scripts_by_family[family],
                FUNCTIONS[0][1],
                0,
                0,
                gate,
                "layout-{}/{}/extra-gate-{}".format(active, family, index),
            )

    def test_active_indices_are_unordered_for_behavior(self):
        width = 6
        active = (5, 0, 2)
        spares = (1, 3, 4)
        for family in FAMILIES:
            scripts = design248.design(width, active, family)
            self.check_scripts(width, scripts)
            self.run_scenario(
                width,
                active,
                spares,
                scripts,
                FUNCTIONS[0][1],
                0,
                0,
                primary_gate(family),
                "unordered-layout/{}".format(family),
            )


class TestJoin248(unittest.TestCase):
    def assert_bad(self, packets, width=4):
        with self.assertRaises(ValueError):
            join248.merge(width, packets)

    def test_local_and_pooled_witness(self):
        binding = "layout4/epoch1"
        packets = [
            (binding, 3, 2, [(1, 1), (7, 0)]),
            (binding, 3, 5, [(2, 1), (5, 0)]),
            (binding, 3, 9, [(4, 1), (12, 0)]),
        ]
        result = join248.merge(4, packets)
        self.assertEqual(result["paid"], 6)
        self.assertEqual(result["distinct"], 6)
        self.assertEqual(result["presses"], 10)
        self.assertEqual(result["local"], (2, 9))
        self.assertEqual(result["witness"], (1, 5, 2, 5))

    def test_duplicate_cost(self):
        binding = "dup-layout/epoch2"
        packets = [
            (binding, 4, 7, [(5, 1), (5, 1), (8, 0), (5, 1)])
        ]
        result = join248.merge(5, packets)
        self.assertEqual(result["paid"], 4)
        self.assertEqual(result["distinct"], 2)
        self.assertEqual(result["presses"], 7)
        self.assertEqual(result["local"], ())
        self.assertIsNone(result["witness"])

    def test_identical_duplicates_across_observers(self):
        binding = "dup-cross/epoch3"
        packets = [
            (binding, 0, 0, [(1, 1), (1, 1)]),
            (binding, 0, 1, [(1, 1), (1, 1)]),
            (binding, 0, 2, [(3, 0)]),
        ]
        result = join248.merge(4, packets)
        self.assertEqual(result["paid"], 5)
        self.assertEqual(result["presses"], 6)
        self.assertEqual(result["local"], ())
        self.assertEqual(result["witness"], (1, 3, 0, 2))

    def test_reject_identity_mismatches(self):
        binding = "inst/epoch"
        self.assert_bad([
            (binding, 0, 0, [(1, 1)]),
            (binding, 0, 0, [(2, 0)]),
        ])
        self.assert_bad([
            (binding, 0, 0, [(1, 1)]),
            (binding, 1, 1, [(2, 0)]),
        ])
        self.assert_bad([
            (binding, 0, 0, [(1, 1)]),
            ("other/epoch", 0, 1, [(2, 0)]),
        ])
        self.assert_bad([("", 0, 0, [(1, 1)])])
        self.assert_bad([(123, 0, 0, [(1, 1)])])
        self.assert_bad([(binding, -1, 0, [(1, 1)])])
        self.assert_bad([(binding, True, 0, [(1, 1)])])
        self.assert_bad([(binding, 0, -1, [(1, 1)])])
        self.assert_bad([(binding, 0, False, [(1, 1)])])

    def test_reject_bad_masks_and_replies(self):
        binding = "inst/epoch"
        bad_observations = [
            [(0, 1)],
            [(-1, 1)],
            [(16, 1)],
            [(True, 1)],
            [(1.0, 1)],
            [(1, True)],
            [(1, False)],
            [(1, 2)],
            [(1, -1)],
            [(1, "1")],
            [(1, None)],
            [(1, 0.0)],
        ]
        for observations in bad_observations:
            self.assert_bad([(binding, 0, 0, observations)])

    def test_reject_malformed_and_inconsistent_duplicates(self):
        binding = "inst/epoch"
        self.assert_bad([(binding, 0, 0)])
        self.assert_bad([(binding, 0, 0, [(1,)])])
        self.assert_bad([(binding, 0, 0, [(1, 0, 2)])])
        self.assert_bad([(binding, 0, 0, [(3, 0), (3, 1)])])
        self.assert_bad([
            (binding, 0, 0, [(3, 0)]),
            (binding, 0, 1, [(3, 1)]),
        ])


if __name__ == "__main__":
    unittest.main()
