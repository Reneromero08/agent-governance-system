"""Exercise abstention, non-identifiability, message limits and proof rejection.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels
"""
import unittest

from atlas import clocks, certify_pair
from audit_states import KERNELS, signatures
from late import menu
from message import combine, receive, send
from observers import (FULL, conjunction, dictionary, examples, is_timer, machine, monotone,
                       pack, refine, register, signatures as future_classes, unpack)
from proofs import audit_lean_certificate, dependencies
from repair import enumeration, seek, unresolved
from tapes import read


def teacher(k):
    table = tuple(int(not k & w) for w in range(1024))
    return table, refine(table)


class Memory(unittest.TestCase):
    def test_word_order(self):
        p, n = examples([0]*9+[1], [2**96-2])
        self.assertEqual((p, n), ({0}, {1}))

    def test_missing_corner(self):
        yes, no = {1, 2}, {4, 8, 16, 32, 64, 128, 256, 512}
        self.assertIsNone(monotone(yes, no))
        self.assertEqual(unresolved(yes, no), {3})
        self.assertEqual(conjunction(yes, no), monotone(yes | {3}, no))
        self.assertNotEqual(monotone(yes, no | {3}), monotone(yes | {3}, no))

    def test_no_unobserved_singleton(self):
        self.assertIsNone(conjunction({1020}, {3}))
        self.assertIsNone(monotone({1020}, {3}))
        self.assertEqual(conjunction({1020}, {1, 2}), teacher(3)[0])

    def test_contradiction(self):
        for learn in (conjunction, monotone):
            with self.assertRaises(ValueError):
                learn({7}, {4})

    def test_signatures_without_timer(self):
        for k in (0, 7, 37, 303, 511, 512, 1023):
            table, classes = teacher(k)
            self.assertEqual(future_classes(table), classes)
            self.assertEqual(clocks(k), signatures(k))

    def test_sparse_is_not_a_timer(self):
        self.assertTrue(is_timer(machine(teacher(511))))
        self.assertFalse(is_timer(machine(teacher(37))))
        self.assertEqual(clocks(37)[1], 37)
        self.assertEqual(clocks(37)[3], 55)
        self.assertEqual(clocks(511)[1], clocks(511)[3])
        self.assertNotEqual(teacher(37)[0][2], teacher(37)[0][6])

    def test_asymmetry(self):
        self.assertEqual(clocks(37)[14], 31)
        self.assertTrue(certify_pair(clocks(37), 31))
        self.assertFalse(certify_pair(clocks(31), 37))
        self.assertFalse(certify_pair(clocks(37), 127))
        self.assertTrue(certify_pair(clocks(512), 1023))

    def test_no_shared_anchor(self):
        matrix = [[(0 if i == j else 1,) for j in range(96)] for i in range(96)]
        self.assertIsNone(register(matrix, matrix, 0, 0))

    def test_raw_alignment_failure(self):
        change = list(range(95, -1, -1))
        words = [0]*95+[32]
        a, b = teacher(7), teacher(511)
        self.assertEqual(dictionary(a, b)[1], 3)
        data = pack(words, a, b)
        self.assertEqual(unpack(data, a, b, change), [b[1][w] for w in reversed(words)])
        self.assertNotEqual(unpack(data, a, b, list(range(96))), unpack(data, a, b, change))
        with self.assertRaises(ValueError):
            unpack(data[:-1], a, b, change)
        with self.assertRaises(ValueError):
            unpack(data, a, b, [0]*96)

    def test_joint_machine(self):
        classes, steps = combine(tuple(teacher(k)[1] for k in KERNELS.values()))
        supported, refused = menu(classes)
        self.assertEqual((len(steps), len(supported), len(refused)), (27, 27, 997))
        self.assertEqual(len(set(clocks(303))), 42)
        self.assertTrue(set(supported) <= set(clocks(303)))
        self.assertEqual(sorted(supported), read("late.json")["supported"])
        for w in range(1024):
            for b in (0, 1):
                self.assertEqual(steps[classes[w]][b], classes[(2*w+b) & FULL])

    def test_joint_format(self):
        data = read("sender.json")
        message = send(0, data["steps"], [0]*10)
        self.assertEqual(message, bytes(60))
        with self.assertRaises(ValueError):
            receive(bytes([31])+message[1:], list(range(96)), 27)
        with self.assertRaises(ValueError):
            receive(message[1:], list(range(96)), 27)

    def test_refusal_examples(self):
        report = read("late.json")
        classes = read("sender.json")["classes"]
        for mask, (x, y) in report["refused"].items():
            self.assertEqual(classes[x], classes[y])
            self.assertNotEqual(bool(x & int(mask)), bool(y & int(mask)))

    def test_no_possible_repair(self):
        self.assertEqual(enumeration([0]*96, [[0]*16]*4, 16), 0)

    def test_all_sites_identical(self):
        self.assertEqual(seek([3]*96, {7}, [0]*16, 4), 0)
        wins = enumeration([0]*96, [[0]*16]*4, 0)
        self.assertEqual(wins.bit_count(), 65536)

    def test_reject_unsound_and_missing(self):
        self.assertTrue(audit_lean_certificate("theorem bad : False := by sorry"))
        with self.assertRaises(ValueError):
            dependencies(["'Bank.decode' depends on axioms: [sorryAx]"], "Bank")
        with self.assertRaises(ValueError):
            dependencies([], "Bank")
