"""Synthesize a new observation from conflicts in an anonymous transcript.

FRAME: bridge
CONSTRUCTION INPUTS: equality, a blank, binary calls on handles and verified past replies
VERIFICATION INPUTS: held-out readings and independently checked future exclusions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, request an operation when observed replies contradict the old representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite black-box relations and transferable observation programs
"""
from collections import Counter, defaultdict
from itertools import product
from hashlib import sha256


def require(ok, text):
    if not ok:
        raise ValueError(text)


def view(row):
    names = {0: 0}
    return tuple(names.setdefault(x, len(names)) for x in row)


def language():
    # Filter blank slots or keep them. Choose a direction and a starting
    # offset. The register stores an unordered family of handles. A bit
    # mask specifies the union of terms retained after reading a symbol.
    for scan, seed, terms, test, reduce, flip, empty in product(
            range(12), range(2), range(1, 16), range(8), range(3), range(2), range(2)):
        yield (scan, seed, terms, test, reduce, flip, empty)


def steps(code, row):
    scan = code[0]
    seq = tuple(x for x in row if x) if scan//6 else row
    if scan//3 % 2:
        seq = seq[::-1]
    return seq[scan % 3:]


class Unavailable(Exception):
    pass


def observe(code, row, combine, trace=None):
    """Only equality, zero and the optional channel are visible here."""
    scan, seed, terms, test, reduce, flip, empty = code
    seq = steps(code, row)
    if not seq:
        return bool(empty)
    reg = {0} if seed else set()
    for x in seq:
        nxt = reg.copy() if terms & 1 else set()
        if terms & 2:
            nxt.add(x)
        if terms & 4:
            nxt.update(combine(y, x) for y in reg)
        if terms & 8:
            nxt.add(combine(x, x))
        flag = (0 in nxt, x in nxt, seq[0] in nxt, len(nxt)>len(reg),
                nxt==reg, x in reg, bool(nxt.intersection(reg)), len(nxt)%2==0)[test]
        if trace is not None:
            trace.append([len(reg), len(nxt), int(flag)])
        reg = nxt
        if (reduce==0 and flag) or (reduce==1 and not flag):
            break
    return flag != bool(flip)


def classify(code, row, channel):
    try:
        return observe(code, row, channel)
    except Unavailable:
        return None


def detect(examples):
    # An empirical lower bound for *any* deterministic read of this view.
    counts = defaultdict(Counter)
    first = {}
    conflicts = []
    mixed = set()
    for i, (row, _, reply) in enumerate(examples):
        key = view(row)
        if (key, not reply) in first and key not in mixed:
            conflicts.append([first[key, not reply], i])
            mixed.add(key)
        first.setdefault((key, reply), i)
        counts[key][reply] += 1
    return dict(count=len(examples), views=len(counts), mixed=len(mixed),
                mistakes=sum(min(c[False], c[True]) for c in counts.values()), pairs=conflicts)


def fit(examples, allow=True):
    history = detect(examples)
    if not history["mixed"]:
        return None, dict(diagnosis=history, request=False, tested=0)
    if not allow:
        return None, dict(diagnosis=history, request=True, tested=0)
    # Counterexample-guided refinement. Before using a new kind of
    # observation, require it to separate actual contradictory replies.
    indices = list(dict.fromkeys(i for pair in history["pairs"] for i in pair))
    front = set(indices)
    indices.extend(i for i in range(len(examples)) if i not in front)
    survivors = list(language())
    tested = len(survivors)
    reductions = []
    cost = Counter()
    for step, i in enumerate(indices):
        row, op, truth = examples[i]
        before = len(survivors)
        calls = op.calls
        survivors = [p for p in survivors if observe(p, row, op)==truth]
        cost.update(program_rows=before, calls=op.calls-calls)
        if before!=len(survivors):
            reductions.append([step, i, before, len(survivors)])
        if not survivors:
            break
    # Charge actual primitive calls to break ties, then prefer fewer
    # terms and a shorter byte encoding in lexicographic order.
    scores = []
    for p in survivors:
        calls = 0
        for row, op, truth in examples:
            before = op.calls
            require(observe(p, row, op)==truth, "inconsistent program")
            calls += op.calls-before
        scores.append((calls, p[2].bit_count(), p))
    scores.sort()
    cost["tiebreak_calls"] = sum(t[0] for t in scores)
    return (scores[0][-1] if scores else None), dict(diagnosis=history, request=True,
          tested=tested, reductions=reductions, cost=dict(cost), survivors=scores,
          generated_sha=sha256(bytes(b for p in language() for b in p)).hexdigest())
