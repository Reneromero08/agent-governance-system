"""Certify the local conditions that allow independent edits to a shared tree.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B routing.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json


def check(ok, message):
    if not ok:
        raise ValueError(message)


def reply(x, p, code):
    # Strip factors of two directly, independently of the search's gcd test.
    diff = (x-p) % 64
    divisor = diff & -diff if diff else 64
    return int(bool(code & divisor))


def verify(tree, lib):
    settings = tuple(range(31))+tuple(range(32, 63))
    groups = defaultdict(set)
    original = {}
    for x in settings:
        # Each single flip after an honest prefix is a different possible run.
        for flip in range(-1, 10):
            node, path = tree, ""
            while True:
                check(len(path) <= 10, "Original depth")
                groups[path].add(x % 16)
                if isinstance(node, int):
                    check(node == x, "Wrong original leaf")
                    original[path] = node
                    break
                t, code, zero, one = node
                original[path] = t+15, code
                b = reply(x, t+15, code) ^ (len(path) == flip)
                path += str(b)
                node = (zero, one)[b]
    check(original == lib.nodes and dict(groups) == lib.groups, "Wrong reference tree")
    expected = {(i, pair) for i in range(15) for pair in combinations(range(4), 2)}
    check(expected == set(lib.patches), "Missing choice")

    totals, digests = Counter(), []
    for i, pair in [(k, ()) for k in range(16)]+sorted(expected):
        qs, stops = lib.patches[i, pair] if pair else ({}, {})
        digests.append([i, pair, qs, stops])
        home = {x for x in settings if x % 16 == i}
        allowed = {i+16*k for k in pair}
        visited = set()

        def walk(path, history):
            visited.add(path)
            live = {x for x in home if sum(reply(x, p, c) != b
                                          for p, c, b in history) <= 1}
            check(not live or i in groups[path], "Local setting escaped original support")
            node = original[path]
            if path in stops:
                check(path not in qs and groups[path] == {i}, "Cut another group's path")
                node = stops[path]
                check(isinstance(node, int) and node in home, "Foreign stop")
                totals["early_stops"] += int(isinstance(original[path], tuple))
            if isinstance(node, int):
                check(path not in qs, "Edited leaf")
                check(live <= {node} or (live | {node}) <= allowed, "Unsafe stop")
                totals["two_live"] += int(len(live) == 2)
                return
            p, code = qs.get(path, node)
            check(p in range(31) and 0 < code < 127, "Invalid request")
            if path in qs:
                check(node[0] % 16 == p % 16 == i, "Wrong owner of a request")
                for x in settings:
                    if x not in home:
                        check(reply(x, *node) == reply(x, p, code), "Changed an outside answer")
                        totals["outside_checks"] += 1
                totals["edits"] += 1
            if p % 16 == i:
                budget = 3+int(i < 15 and not pair and i == p)
                check(sum(q == p for q, _, _ in history) < budget, "Repeated or missing peer")
                totals["inventory_checks"] += 1
            for bit in range(2):
                walk(path+str(bit), history+((p, code, bit),))

        walk("", ())
        check(set(qs) | set(stops) <= visited, "Unused changes")
        totals["prefixes"] += len(visited)
        totals["modes"] += 1

    return dict(checks=totals, profiles=7**15, reference_prefixes=len(original),
                certificates_sha256=sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest())


def audit_tree(tree, symbols, yes, added):
    """Independently inspect even branches that no single inversion can reach."""
    count = Counter()

    def visit(node, history, possible):
        check(len(history) <= 10, "Depth")
        if isinstance(node, int):
            check(0 <= node < 64, "Out of range")
            for x in possible:
                check(yes[x] >> node & 1, "Unwitnessed command")
            count["leaves"] += 1
            count["unreachable"] += int(not possible)
            count["ambiguous"] += int(len(possible) > 1)
            count["settings_at_stops"] += len(possible)
            return
        p, j, code, lo, hi = node
        check(p in range(31) and 0 < code < 127 and
              j == history.count(p) < 3+int(p in added), "Illegal physical request")
        for b, child in enumerate((lo, hi)):
            costs = {x: n+((code >> symbols[x][p] & 1) != b) for x, n in possible.items()}
            visit(child, history+(p,), {x: n for x, n in costs.items() if n <= 1})

    visit(tree, (), dict.fromkeys(range(62), 0))
    return count
