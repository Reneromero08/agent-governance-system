"""Compile a single policy for all remaining wirings and replay it on renamed instruments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 separate quoting, placing and using a minimum observer bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from hashlib import sha256
from itertools import chain, combinations
import os
from pathlib import Path
from random import Random
from struct import pack, iter_unpack
import subprocess
import tempfile
from typing import NamedTuple

from groups import HERE, bits, insist


def balanced(names):
    """Independent enumeration by recursively splitting a known roster."""
    if len(names) == 1:
        yield {}
        return
    for tail in combinations(names[1:], len(names)//2-1):
        left = (names[0],)+tail
        right = tuple(j for j in names if j not in left)
        between = {tuple(sorted((i, j))): len(names).bit_length()-1 for i in left for j in right}
        for a in balanced(left):
            for b in balanced(right):
                yield between | a | b


class Instruments:
    def __init__(self, p, rig, seed):
        self.rig = rig
        self.hash = sha256()
        rng = Random(seed)
        tables = {bytes(tree[e] for e in p.edges) for tree in balanced(p.names)}
        insist(tables == set(p.tables), "Wrong wiring population")
        self.charts = []
        for world, table in enumerate(p.tables):
            # Each column gets a fresh alphabet. Its local name 0 means
            # the smaller of its two singleton letters.
            matrix = [bytearray(p.n) for _ in range(2*p.n)]
            for j in p.names:
                code = rng.sample(range(256), p.n.bit_length()+1)
                code[:2] = sorted(code[:2])
                for i in p.names:
                    for u in (0, 1):
                        level = u if i == j else 1+table[p.index[i, j]]
                        matrix[2*i+u][j] = code[level]
            archive = rig.store(tuple(bytes(r) for r in matrix))
            self.hash.update(b"".join(archive))
            local = []
            for col in zip(*archive):
                counts = Counter(col)
                order = sorted(counts, key=lambda v: (counts[v], v))
                insist([counts[z] for z in order] == [1, 1, 2, 4]+([8] if p.n == 8 else []),
                       "Invalid frequencies")
                local.append({v: k for k, v in enumerate(order)})
            chart = tuple(tuple(m[v] for m, v in zip(local, row)) for row in archive)
            insist(all(row == p.readings(world, x//2, x%2) for x, row in enumerate(chart)),
                   "Bad local coordinates")
            self.charts.append(chart)

    def hear(self, w, i, j, size):
        both = [self.charts[w][2*i+b][j] for b in (0, 1)]
        insist(i != j and both[0] == both[1] >= 2, "Different private settings leak information")
        return 1 << (both[0]-1) == size


def compiler():
    home = Path(os.environ["TMPDIR"]).resolve(strict=True)
    kind = subprocess.check_output(["findmnt", "-no", "FSTYPE", "-T", str(home)], text=True)
    insist(kind.strip() not in ("tmpfs", "ramfs"), "Use managed disk-backed Scratch")
    binary = Path(tempfile.mkdtemp(dir=home, prefix="deployment-"))/"synthesize"
    subprocess.run(["rustc", "--edition=2021", "-O", str(HERE/"deploy.rs"), "-o", str(binary)], check=True)
    return binary


def synthesize(p, worlds, limit, binary, fixed=None):
    """Only the set implied by the transcript enters here."""
    members = list(bits(worlds))
    insist(0 < len(members) <= 4 and 1 <= limit < 16, "Unsupported subgame")
    rows = [p.readings(w, i, u) for w in members for i in p.names for u in (0, 1)]
    candidates = (fixed,) if fixed is not None else p.placements(worlds, True)
    for lows in candidates:
        stock = tuple(3+int(i not in lows) for i in p.names)
        packed = sum(k << (4*i) for i, k in enumerate(stock))
        line = " ".join(map(str, [p.n, p.n.bit_length()+1, limit, packed, *chain.from_iterable(rows)]))
        out = subprocess.check_output([str(binary)], input=(line+"\n").encode())
        ok, _, *words = map(int, out.split())
        if ok:
            return stock, words
    raise ValueError("No joint upper witness")


class Answer(NamedTuple):
    label: int
    possible: int
    clean: int


def compile_policy(p, worlds, stock, words, depth):
    """Determine a leaf's address without ever selecting a particular wiring."""
    n = p.n
    start = [(2*i+u, p.readings(w, i, u), 0)
             for w in bits(worlds) for i in p.names for u in (0, 1)]
    program = iter(words)

    def visit(possible, used, d):
        code = next(program, None)
        insist(possible and code is not None and d >= 0, "Bad prefix")
        if code == 0:
            labels = {v for v, _, _ in possible}
            insist(len(labels) == 1, "Ambiguous answer")
            return Answer(labels.pop(), len(possible), sum(k == 0 for _, _, k in possible))
        i, mask, order = code >> 6, code & 62, code & 1
        insist(0 <= i < n and 0 < mask < 1 << (n.bit_length()+1) and used[i] < stock[i],
               "Overspent or illegal question")
        rest = used.copy()
        rest[i] += 1
        children = [None, None]
        for answer in (order, 1-order):
            after = []
            for label, row, errors in possible:
                debt = errors+((mask >> row[i] & 1) != answer)
                if debt <= 1:
                    after.append((label, row, debt))
            children[answer] = visit(after, rest, d-1)
        return i, used[i], mask, *children

    policy = visit(start, [0]*n, depth)
    insist(next(program, None) is None, "Trailing words")
    return policy


def replay(policy, chart, stock, control=False):
    """Use raw calibration coordinates and inject faults at every installed copy."""
    totals = Counter()
    faults = [None]+[(i, j) for i, copies in enumerate(stock) for j in range(copies)]
    for x, row in enumerate(chart):
        for bad in faults:
            node, contacts = policy, set()
            while not isinstance(node, Answer):
                i, j, mask, left, right = node
                insist((i, j) not in contacts and 0 <= j < stock[i], "Repeated copy")
                contacts.add((i, j))
                reply = (mask >> row[i] & 1) ^ (bad == (i, j))
                node = right if reply else left
            if control:
                totals.update(trials=1, errors=int(node.label != x),
                              clean_errors=int(bad is None and node.label != x))
                continue
            insist(node.label == x, "Wrong private setting")
            totals.update(ambiguous_after=int(node.possible > 1),
                          clean_ambiguous=int(bad is None and node.clean > 1))
            totals.update(assignments=1, paths=int(bad is None or bad in contacts),
                          clean_cost=len(contacts) if bad is None else 0)
            totals["worst"] = max(totals["worst"], len(contacts))
    return totals


def calibration_leaves(p, tree, lab):
    def visit(node, worlds, d):
        if not node:
            yield worlds, d
            return
        k, low, high = node
        i, j, size = p.questions[k]
        yes = worlds & p.answers[k]
        measured = sum(1 << w for w in bits(worlds) if lab.hear(w, i, j, size))
        insist(yes == measured and 0 < yes < worlds, "Calibration drift")
        yield from visit(low, worlds ^ yes, d+1)
        yield from visit(high, yes, d+1)

    return list(visit(tree, p.all, 0))


def deploy(p, lab, tree, binary, kind):
    leaves = calibration_leaves(p, tree, lab)
    counts, stats, depths = Counter(), Counter(), Counter()
    control = {d: Counter() for d in (8, 9)} if kind == "joint" else {}
    digest = sha256()
    digest.update(str(tree).encode())
    covered = 0
    for worlds, d in leaves:
        insist(not (worlds & covered), "Repeated world")
        covered |= worlds
        counts[worlds.bit_count()] += 1
        stats.update(calibration=d*worlds.bit_count())
        if p.matching_count(worlds) > 1:
            stats.update(uncertain_wirings=worlds.bit_count())
        if kind == "handoff":
            fixed = next(p.placements(worlds))
            tasks = [(1 << j, fixed, 8) for j in bits(worlds)]
        elif p.n == 4:
            k = worlds.bit_count()
            tasks = [(worlds, (0,) if k > 1 else None, 6+k)]
        else:
            tasks = [(worlds, None, 9 if kind == "joint" else 8)]
        for beliefs, fixed, bound in tasks:
            stock, words = synthesize(p, beliefs, bound, binary, fixed)
            total = sum(stock)
            insist(total == (28 if p.n == 8 else 14+(beliefs.bit_count() > 1)), "Wrong bank")
            code, = lab.rig.store((pack(f"<{len(words)}H", *words),))
            digest.update(bytes(stock)+code)
            policy = compile_policy(p, beliefs, stock, (u for u, in iter_unpack("<H", code)), bound)
            if kind == "joint" and beliefs.bit_count() > 1:
                # Retrospective control. Give the same equipment to a
                # controller that assumes the first compatible wiring.
                assumed = beliefs & -beliefs
                lows = tuple(i for i, v in enumerate(stock) if v == 3)
                for limit in control:
                    bank, test = synthesize(p, assumed, limit, binary, lows)
                    insist(bank == stock, "Control changed the equipment")
                    guess = compile_policy(p, assumed, bank, test, limit)
                    digest.update(pack(f"<{len(test)}H", *test))
                    for w in bits(beliefs):
                        counter = replay(guess, lab.charts[w], bank, control=True)
                        if assumed == 1 << w:
                            insist(not counter["errors"], "Failed its own wiring")
                        control[limit].update(counter)
            for world in bits(beliefs):
                result = replay(policy, lab.charts[world], stock)
                cost = result.pop("worst")
                insist(cost <= bound, "Exceeded depth")
                depths[d, total, cost] += 1
                stats.update(result)
    insist(covered == p.all, "Missing wirings")
    return dict(totals=stats, leaves=counts, sha256=digest.hexdigest(), guess=control,
                outcomes=[[*key, depths[key]] for key in sorted(depths)])
