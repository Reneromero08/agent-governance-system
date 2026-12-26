"""Replay shared deployment trees under fixed and independently changing wiring.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover the addressed setting without decoding the hidden wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from hashlib import sha256
from struct import iter_unpack, pack

from wire import Answer, bits, calibration_leaves, compile_policy, insist, synthesize


def shape(p, worlds):
    """The support signature proposes a permutation. Compare complete rows."""
    _, order = p.signature(worlds)
    axes = [p.index[order[i], order[j]] for i, j in p.edges]
    return sorted(bytes(p.tables[k][e] for e in axes) for k in bits(worlds))


def repair(p, tree):
    """Split the difficult endpoints, leaving all other questions unchanged."""
    pair = shape(p, 1 | (1 << 9))

    def ready(w):
        return w.bit_count() == 1 or (w.bit_count() == 2 and shape(p, w) == pair)

    def visit(node, w):
        if node:
            q, a, b = node
            return q, visit(a, w & ~p.answers[q]), visit(b, w & p.answers[q])
        if ready(w):
            return ()
        for q, mask in enumerate(p.answers):
            if ready(w & ~mask) and ready(w & mask):
                return q, (), ()
        raise ValueError("Needs more than one extra question")

    return visit(tree, p.all)


def play(policy, row, bad):
    trace = []
    while not isinstance(policy, Answer):
        i, j, code, left, right = policy
        answer = (code >> row[i] & 1) ^ (bad == (i, j))
        trace.append((i, j, code, answer))
        policy = right if answer else left
    return tuple(trace), policy


def switching(node, charts, label, bad, path=()):
    """Take the union of honest replies afresh at each node before fault injection."""
    if isinstance(node, Answer):
        yield path, node.label
        return
    i, j, code, left, right = node
    answers = {(code >> chart[label][i] & 1) ^ (bad == (i, j)) for chart in charts}
    for bit in sorted(answers):
        yield from switching(right if bit else left, charts, label, bad,
                             path+((i, j, code, bit),))


def score(policy, charts, stock, depth, equal, counts):
    faults = [None]+[(i, j) for i, n in enumerate(stock) for j in range(n)]
    n = len(charts)
    for x in range(16):
        for bad in faults:
            results = [play(policy, chart[x], bad) for chart in charts]
            distinct = {path for path, _ in results}
            if n > 1:
                counts["uncertain"] += n
                counts["clean_uncertain"] += n * (bad is None)
                if len(distinct) > 1:
                    counts["vary_clean" if bad is None else "vary_fixed_bad"] += n
            for path, node in results:
                cost = len(path)
                insist(node.label == x and cost <= depth, "Wrong answer or overrun")
                insist(len({(i, j) for i, j, _, _ in path}) == cost and
                       all(0 <= j < stock[i] for i, j, _, _ in path), "Invalid stock")
                counts["assignments"] += 1
                counts["max_replies"] = max(cost, counts["max_replies"])
                counts["unique"] += n > 1 and node.possible == 1
                if bad is None:
                    counts["clean_cost"] += cost
                    counts["unique_clean"] += n > 1 and node.clean == 1
                    counts["unique_allow_fault"] += n > 1 and node.possible == 1
                    insist(node.clean == sum(t == path for t, _ in results), "Wrong clean count")
            # Enumerate all answer paths. Distinct histories with the same
            # next bit share an identical continuation because rewiring is free.
            switched = list(switching(policy, charts, x, bad))
            counts["switch_paths"] += len(switched)
            counts["switch_wrong"] += sum(y != x for _, y in switched)
            insist(distinct <= {t for t, _ in switched}, "Static path lost")
            if equal:
                insist(len(distinct) == 1 and switched == [(results[0][0], x)],
                       "Fault equality or switching failed")


def run(p, lab, tree, engines, mode, original=None):
    leaves = calibration_leaves(p, tree, lab)
    pair = shape(p, 1 | (1 << 9))
    counts, costs, changed = Counter(), Counter(), []
    digest = sha256(str(tree).encode())
    covered = 0
    for w, d in leaves:
        insist(not w & covered, "Overlapping endpoints")
        covered |= w
        size = w.bit_count()
        easy = size == 2 and shape(p, w) == pair
        if mode == "original":
            kind, depth = "plain", 9
        elif size == 1:
            kind, depth = "plain", 8
        elif easy and mode in ("selective", "repair"):
            kind, depth = "equal", 10
        else:
            insist(mode in ("clean", "selective"), "Unexpected unrepaired endpoint")
            kind, depth = "clean", 9 if easy else 11
        fixed = None
        if original is not None and mode != "original":
            before = {original[j] for j in bits(w)}
            insist(len(before) == 1, "Repair crossed endpoints")
            prior, previous_bank = before.pop()
            fixed = tuple(i for i in p.names if previous_bank[i] == 3)
        stock, words = synthesize(p, w, depth, engines[kind], fixed)
        insist(sum(stock) == 28, "Incorrect bill")
        code, = lab.rig.store((pack(f"<{len(words)}H", *words),))
        digest.update(bytes(stock)+code)
        order = (v for v, in iter_unpack("<H", code))
        policy = compile_policy(p, w, stock, order, depth)
        charts = [lab.charts[j] for j in bits(w)]
        totals = Counter()
        score(policy, charts, stock, depth, kind == "equal" or size == 1, totals)
        cap = totals.pop("max_replies")
        costs[d, size, cap] += 1
        counts.update(totals)
        if mode == "original":
            if size > 1:
                # The pinned baseline digest also includes two guess controls.
                low = tuple(i for i in p.names if stock[i] == 3)
                for bound in (8, 9):
                    _, test = synthesize(p, w & -w, bound, engines["plain"], low)
                    digest.update(pack(f"<{len(test)}H", *test))
            for j in bits(w):
                original[j] = d, stock
        elif original is not None:
            if d != prior:
                insist(d == prior+1, "Calibration change")
                changed.extend(bits(w))
            insist(previous_bank == stock, "Changed the original placement")
        counts["calibration"] += d*size
    insist(covered == p.all and counts["assignments"] == 315*16*29, "Incomplete replay")
    if mode != "original":
        insist(not counts["vary_clean"], "Clean trace changed")
    return dict(totals=counts, endpoints=[[*k, costs[k]] for k in sorted(costs)],
                extra_question=sorted(changed), sha256=digest.hexdigest())
