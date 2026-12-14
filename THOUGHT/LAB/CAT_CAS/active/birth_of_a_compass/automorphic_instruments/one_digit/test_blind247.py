"""Synthetic controls for anonymous counterexamples and minimum remedies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_blind247
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses to proposed changes in allowances
"""
import unittest

from blind247 import discover


def make_oracle(width, addresses, rows, twist="clean", inhibitor=None):
    ax, ay, ap = addresses

    def raw(row, mask):
        x = 1 if mask & (1 << ax) else 0
        y = 1 if mask & (1 << ay) else 0
        p = 1 if mask & (1 << ap) else 0
        if twist == "swap" and row % 2:
            x, p = p, x
        if twist == "priority":
            x = x and not p
        elif twist == "interior":
            x = x and ((not p) or y)
        elif twist == "inhibitor":
            i = 1 if mask & (1 << inhibitor) else 0
            x = x and not i
        return bool(rows[row](x, y, p))

    return raw, [raw(r, 0) for r in range(len(rows))]


def subsets_of(mask):
    out = []
    j = mask
    while j:
        out.append(j)
        j = (j - 1) & mask
    return out


def actual_influential(width, raw, rows):
    found = set()
    for r in range(rows):
        vals = [raw(r, m) for m in range(1 << width)]
        for a in range(width):
            bit = 1 << a
            for m in range(1 << width):
                if not m & bit and vals[m] != vals[m | bit]:
                    found.add(a)
                    break
    return sorted(found)


def check_tree_shape(test, node):
    if "recommend" in node:
        test.assertEqual(set(node), {"recommend"})
        rec = node["recommend"]
        test.assertTrue(rec is None or type(rec) is int)
        return
    test.assertEqual(set(node), {"ask", "yes", "no"})
    test.assertTrue(type(node["ask"]) is int and node["ask"] > 0)
    check_tree_shape(test, node["yes"])
    check_tree_shape(test, node["no"])


def validate(test, result, width, initial, raw):
    test.assertEqual(set(result), {"actions", "trace", "reversal", "crossing", "tree"})
    actions = result["actions"]
    test.assertTrue(all(type(a) is int and 0 <= a < width for a in actions))
    test.assertEqual(actions, sorted(set(actions)))
    obs = {(r, 0): bool(b) for r, b in enumerate(initial)}
    seen = set()
    for entry in result["trace"]:
        test.assertTrue(isinstance(entry, list) and len(entry) == 3)
        r, m, v = entry
        test.assertTrue(type(r) is int and type(m) is int and type(v) is int)
        test.assertTrue(0 <= r < len(initial) and 0 < m < (1 << width) and v in (0, 1))
        test.assertNotIn((r, m), seen)
        seen.add((r, m))
        test.assertEqual(bool(v), raw(r, m))
        obs[(r, m)] = bool(v)
    rev = result["reversal"]
    if rev is not None:
        test.assertEqual(len(rev), 3)
        r, small, large = rev
        test.assertNotEqual(small, large)
        test.assertEqual(small & ~large, 0)
        test.assertIn((r, small), obs)
        test.assertIn((r, large), obs)
        test.assertTrue(obs[(r, small)])
        test.assertFalse(obs[(r, large)])
    cross = result["crossing"]
    if cross is not None:
        test.assertEqual(len(cross), 4)
        r1, r2, a, b = cross
        test.assertNotEqual(r1, r2)
        test.assertIn((r1, a), obs)
        test.assertIn((r1, b), obs)
        test.assertIn((r2, a), obs)
        test.assertIn((r2, b), obs)
        test.assertTrue(obs[(r1, a)] and not obs[(r1, b)])
        test.assertFalse(obs[(r2, a)] or not obs[(r2, b)])
    check_tree_shape(test, result["tree"])
    active = sum(1 << a for a in actions)
    choices = subsets_of(active)
    for r, base in enumerate(initial):
        if base:
            continue
        node = result["tree"]
        while "ask" in node:
            m = node["ask"]
            test.assertIn((r, m), obs)
            test.assertEqual(obs[(r, m)], raw(r, m))
            node = node["yes"] if raw(r, m) else node["no"]
        rec = node["recommend"]
        working = [m for m in choices if raw(r, m)]
        if working:
            best = min(m.bit_count() for m in working)
            test.assertIsNotNone(rec)
            test.assertEqual(rec & ~active, 0)
            test.assertTrue(raw(r, rec))
            test.assertEqual(rec.bit_count(), best)
        else:
            test.assertIsNone(rec)
    return obs


def run_width(width, initial, raw):
    log = []

    def ask(r, m):
        log.append((r, m))
        return raw(r, m)

    result = discover(width, initial, ask)
    return result, log


def permute_mask(mask, mapping):
    out = 0
    for old, new in enumerate(mapping):
        if mask & (1 << old):
            out |= 1 << new
    return out


class Study247(unittest.TestCase):
    def check_run(self, width, initial, raw, log, result):
        self.assertEqual(len(log), len(result["trace"]))
        self.assertEqual(len(log), len(set(log)))
        self.assertTrue(all(m > 0 for _, m in log))
        expect = [[r, m, int(raw(r, m))] for r, m in log]
        self.assertEqual(result["trace"], expect)
        return validate(self, result, width, initial, raw)

    def test_clean_nested_tree_and_clear_challenge(self):
        width = 6
        rows = [
            lambda x, y, p: x,
            lambda x, y, p: x and y,
            lambda x, y, p: x and y and p,
            lambda x, y, p: False,
            lambda x, y, p: True,
        ]
        raw, initial = make_oracle(width, (4, 1, 5), rows, "clean")
        result, log = run_width(width, initial, raw)
        self.check_run(width, initial, raw, log, result)
        self.assertEqual(result["actions"], [1, 4, 5])
        self.assertIsNone(result["reversal"])
        self.assertIsNone(result["crossing"])
        self.assertTrue(any(r == 4 for r, _ in log))
        recs = []
        for r in range(4):
            node = result["tree"]
            while "ask" in node:
                node = node["yes"] if raw(r, node["ask"]) else node["no"]
            recs.append(node["recommend"])
        self.assertEqual(recs, [16, 18, 50, None])

    def test_priority_reversal_and_minimum(self):
        width = 6
        rows = [
            lambda x, y, p: x,
            lambda x, y, p: x and y,
            lambda x, y, p: p,
            lambda x, y, p: False,
        ]
        raw, initial = make_oracle(width, (3, 0, 5), rows, "priority")
        result, log = run_width(width, initial, raw)
        self.check_run(width, initial, raw, log, result)
        self.assertEqual(result["actions"], actual_influential(width, raw, len(rows)))
        self.assertEqual(result["actions"], [0, 3, 5])
        self.assertIsNotNone(result["reversal"])

    def test_interior_restoration_and_reversal(self):
        width = 5
        rows = [
            lambda x, y, p: x,
            lambda x, y, p: x and y,
            lambda x, y, p: False,
        ]
        raw, initial = make_oracle(width, (1, 4, 2), rows, "interior")
        result, log = run_width(width, initial, raw)
        self.check_run(width, initial, raw, log, result)
        self.assertEqual(result["actions"], actual_influential(width, raw, len(rows)))
        self.assertEqual(result["actions"], [1, 2, 4])
        self.assertIsNotNone(result["reversal"])
        self.assertTrue(raw(0, 1 << 1) and not raw(0, (1 << 1) | (1 << 2)))
        self.assertTrue(raw(0, (1 << 1) | (1 << 2) | (1 << 4)))

    def test_inhibitor_omitted_control_exposed(self):
        width = 7
        rows = [
            lambda x, y, p: x,
            lambda x, y, p: p,
            lambda x, y, p: y,
            lambda x, y, p: x and y,
            lambda x, y, p: False,
        ]
        raw, initial = make_oracle(width, (4, 2, 6), rows, "inhibitor", 0)
        result, log = run_width(width, initial, raw)
        self.check_run(width, initial, raw, log, result)
        self.assertEqual(result["actions"], actual_influential(width, raw, len(rows)))
        self.assertEqual(result["actions"], [0, 2, 4, 6])
        self.assertIn(0, result["actions"])
        self.assertIsNotNone(result["reversal"])

    def test_crossover_crossing_not_reversal(self):
        width = 6
        rows = [
            lambda x, y, p: x,
            lambda x, y, p: x,
            lambda x, y, p: x and y,
            lambda x, y, p: x and y,
        ]
        raw, initial = make_oracle(width, (5, 1, 3), rows, "swap")
        result, log = run_width(width, initial, raw)
        self.check_run(width, initial, raw, log, result)
        self.assertEqual(result["actions"], actual_influential(width, raw, len(rows)))
        self.assertEqual(result["actions"], [1, 3, 5])
        self.assertIsNone(result["reversal"])
        self.assertIsNotNone(result["crossing"])
        r1, r2, a, b = result["crossing"]
        self.assertTrue(raw(r1, a) and not raw(r1, b))
        self.assertTrue(not raw(r2, a) and raw(r2, b))

    def test_no_remedy_and_all_clear(self):
        width = 4
        raw, initial = make_oracle(width, (0, 1, 2),
                                   [lambda x, y, p: False] * 3, "clean")
        result, log = run_width(width, initial, raw)
        self.check_run(width, initial, raw, log, result)
        self.assertEqual(result["actions"], [])
        self.assertEqual(result["tree"], {"recommend": None})
        self.assertIsNone(result["reversal"])
        self.assertIsNone(result["crossing"])
        raw, initial = make_oracle(width, (0, 1, 2),
                                   [lambda x, y, p: True] * 2, "clean")
        result, log = run_width(width, initial, raw)
        self.check_run(width, initial, raw, log, result)
        self.assertEqual(result["actions"], [])
        self.assertEqual(result["tree"], {"recommend": None})
        self.assertTrue(len(result["trace"]) > 0)

    def test_permuted_addresses(self):
        width = 6
        mapping = [2, 4, 0, 5, 1, 3]
        rows = [
            lambda x, y, p: x,
            lambda x, y, p: x and y,
            lambda x, y, p: p,
            lambda x, y, p: False,
        ]
        raw, initial = make_oracle(width, (3, 0, 5), rows, "priority")
        base, log = run_width(width, initial, raw)
        self.check_run(width, initial, raw, log, base)
        inverse = [0] * width
        for old, new in enumerate(mapping):
            inverse[new] = old

        def raw_new(r, m):
            return raw(r, permute_mask(m, inverse))

        other, log2 = run_width(width, initial, raw_new)
        self.check_run(width, initial, raw_new, log2, other)
        self.assertEqual(other["actions"],
                         sorted(mapping[a] for a in base["actions"]))
        for r in range(len(rows)):
            old_node = base["tree"]
            while "ask" in old_node:
                old_node = old_node["yes"] if raw(r, old_node["ask"]) else old_node["no"]
            new_node = other["tree"]
            while "ask" in new_node:
                new_node = new_node["yes"] if raw_new(r, new_node["ask"]) else new_node["no"]
            old_rec = old_node["recommend"]
            new_rec = new_node["recommend"]
            if old_rec is None:
                self.assertIsNone(new_rec)
            else:
                self.assertEqual(new_rec, permute_mask(old_rec, mapping))
        self.assertIsNotNone(other["reversal"])
        if base["crossing"] is not None:
            self.assertIsNotNone(other["crossing"])

    def test_331_rows_width14_cost_and_profiles(self):
        width = 14
        rows = 331
        funcs = [
            lambda x, y, p: x,
            lambda x, y, p: y,
            lambda x, y, p: p,
            lambda x, y, p: x and y,
            lambda x, y, p: x and p,
            lambda x, y, p: y and p,
            lambda x, y, p: x or y,
            lambda x, y, p: x or (y and p),
            lambda x, y, p: x and y and p,
            lambda x, y, p: False,
        ]
        table = [funcs[i % len(funcs)] for i in range(rows)]
        raw, initial = make_oracle(width, (11, 2, 7), table, "inhibitor", 9)
        result, log = run_width(width, initial, raw)
        self.check_run(width, initial, raw, log, result)
        self.assertEqual(result["actions"], [2, 7, 9, 11])
        self.assertLess(len(log), 20000)
        self.assertIsNotNone(result["reversal"])
        active = sum(1 << a for a in result["actions"])
        profile = set(subsets_of(active))
        by_row = {}
        for r, m, _ in result["trace"]:
            by_row.setdefault(r, set()).add(m)
        for r in range(rows):
            self.assertTrue(profile <= by_row.get(r, set()))


if __name__ == "__main__":
    unittest.main()
