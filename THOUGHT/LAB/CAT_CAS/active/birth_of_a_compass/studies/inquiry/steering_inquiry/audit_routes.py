"""Reconstruct feasible deadlines, exact sequence counts and decision trees independently.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from functools import cache

from learner import ALL, ROWS, SITES, check
from audit_model import extend, prediction


def gaps(paid, kernels, endpoint):
    # Monotonicity identifies a veto filter iff its maximal approval
    # and all minimal rejections were seen. One missing response also
    # requires the neighbors of its missing boundary to be determined.
    words, seen = [0]*96, set()
    first = {}
    for end, failures in enumerate(paid, 1):
        words = [(2*w+((failures >> i) & 1)) % 1024 for i, w in enumerate(words)]
        if end < 10:
            continue
        seen.update(words)
        if end < 28:
            continue
        for k in kernels:
            if k in first:
                continue
            holes = ({1023 ^ k} | {1 << i for i in range(10) if k >> i & 1})-seen
            if len(holes) == 1:
                x, = holes
                if all((x ^ (1 << i)) in seen for i in range(10) if not k >> i & 1):
                    first[k] = (end, x)
    final = {}
    if endpoint:
        missing = set(range(1024))-seen
        for k in kernels:
            if (1023 ^ k) in seen and all(1 << i in seen for i in range(10) if k >> i & 1):
                final[k] = []
            else:
                no = {w for w in seen if w & k}
                yes = seen-no
                final[k] = [w for w in missing if not any(w & v == w for v in yes)
                            and not any(w & v == v for v in no)]
    return first, final


def tasks(past, gap, left):
    # Compile one chronological disagreement suffix for each eligible
    # (row, deadline) pair. The policy may change after each reply.
    out = []
    words = [sum(((b >> h) & 1) << i for i, b in enumerate(reversed(past[-10:]))) for h in ROWS]
    for d in range(1, left+1):
        demands = tuple((gap >> i) & 1 for i in reversed(range(d)))
        out.extend((h, demands) for h, w in enumerate(words) if w % (1 << (10-d)) == gap >> d)
    return tuple(out)


def route(needs, bad):
    result = []
    for h, bits in needs:
        if bits[0] == bad >> h & 1:
            if len(bits) == 1:
                return None
            result.append((h, bits[1:]))
    return tuple(result)


def availability(needs, boards, replies):
    # Independent enumeration. Each bit represents one of the 65,536
    # four-site sequences. Intersect addresses along each demand.
    occupied = 0
    for h, bits in needs:
        allowed = (1 << 65536)-1
        for i, b in enumerate(bits):
            allowed &= sum(MASKS[i][j] for j in SITES if (boards[i][j] >> h ^ replies[i][j]) & 1 == b)
        occupied |= allowed
    return occupied.bit_count()


def addresses(i, j):
    block = 16**i
    stride = 16*block
    return (((1 << 65536)-1)//((1 << stride)-1))*(((1 << block)-1) << (j*block))


MASKS = tuple(tuple(addresses(i, j) for j in SITES) for i in range(4))


def best(needs, boards):
    @cache
    def solve(i, pending):
        if pending is None:
            return 2**(4-i), 32**(4-i)
        if not pending:
            return 0, 0
        optimum = random = 0
        for col in boards[i]:
            left, u = solve(i+1, route(pending, col))
            right, v = solve(i+1, route(pending, ALL ^ col))
            optimum = max(optimum, left+right)
            random += u+v
        return optimum, random
    values = solve(0, needs)
    solve.cache_clear()
    return values


def pool(k, past):
    removed = 0
    for i, bad in enumerate(reversed(past)):
        if k >> i & 1:
            removed |= bad
    return ALL ^ removed


def rank(needs, col, p, total, kind, eligible, r):
    if kind == "split":
        return min((col & eligible).bit_count(), (eligible & ~col).bit_count())
    if kind == "cover":
        branches = [0, 0]
        for h, bits in needs:
            sign = (col >> h & 1) ^ bits[0]
            branches[sign] += 1 << (r-len(bits))
        cap = 2**(r-1)
        a, b = (min(s, cap) for s in branches)
        return a+b, -abs(a-b)
    p = total-p if kind == "reverse" else p
    pay = (1, 1) if kind == "equal" else (total-p, p)
    signs = {(len(bits), (col >> h & 1) ^ bits[0]) for h, bits in needs}
    return tuple(sum(pay[y] for n, y in signs if n == depth) for depth in range(1, r+1))


def walk(needs, k, past, model, slope, boards, patterns, kind, trace=None, answers=None, i=0, gap=None):
    # With a trace, follow just the recorded physical answers. Without
    # one, traverse both children to integrate the policy on fair bits.
    if trace is None and not needs:
        return 0
    p, denominator = ([1]*16, 2)
    if kind in ("forecast", "reverse") or (trace is not None and kind != "cover"):
        p, denominator = prediction(model, patterns[i], boards[i], slope)
    eligible = pool(k, past)
    scores = [rank(needs, col, p[j], denominator, kind, eligible, 4-i)
              for j, col in enumerate(boards[i])]
    top = max(scores)
    ties = [j for j in SITES if scores[j] == top]
    j = ties[0]
    total = 0
    for y in ((0, 1) if answers is None else (answers[i][j],)):
        bad = boards[i][j] ^ (y*ALL)
        new = past[1:]+[bad]
        pending = route(needs, bad)
        if trace is not None:
            want = dict(site=j, y=y, pool=pool(k, new))
            if kind == "cover":
                want.update(best=ties)
            else:
                want.update(ties=len(ties), p=p[j], total=denominator)
            check(want == trace["path"][i], "Decision, feedback, forecast or tie mismatch")
            if pending is None or i == 3:
                label = int(not k & gap) if pending is None else None
                check(len(trace["path"]) == i+1 and trace["label"] == label, "Bad stopping decision")
                return int(label is not None)
        if pending is None:
            total += 2**(3-i)
        else:
            m = extend(model, patterns[i], bad, slope) if kind != "cover" else model
            total += walk(pending, k, new, m, slope, boards, patterns, kind, trace, answers, i+1, gap)
    return total
