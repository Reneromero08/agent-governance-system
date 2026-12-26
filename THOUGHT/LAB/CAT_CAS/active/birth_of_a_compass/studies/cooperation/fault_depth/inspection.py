"""Check both ends by scoring the complete transcript in plain integer arithmetic.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 bound the binary communication needed to correct one bad observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays
OFF-FRAME: calibration audit of systematic errors in composition
"""
from collections import Counter
from itertools import product
from math import gcd

from synthesis import decide

PIVOTS = tuple(range(-15, 16))
SETTINGS = tuple(product(PIVOTS, (0, 32)))
COPIES = tuple(product(PIVOTS, range(3)))


def answer(t, code, offset):
    bit = gcd(64, offset-t)
    return int(bool(code & bit))


def require(test, message):
    if not test:
        raise ValueError(message)


def opening():
    # All binary partitions up to complementation. Even code makes an
    # odd difference send zero. Include constants and one extra residue.
    candidates = [tuple(answer(t, code, d+a) for d, a in SETTINGS)
                  for t in range(-15, 17) for code in range(0, 128, 2)]
    unique = sorted(set(candidates))

    def cost(h, transcript, replies):
        errors = [sum(x != r for x, r in zip(row, replies, strict=True))
                  for row in zip(*transcript, strict=True)]
        value = 0
        for i in range(0, 62, 2):
            x, y = errors[i:i+2]
            if max(x, y) <= 1:
                value += (h+2, 2, 1)[x+y]
        return value

    possible = [q for q in unique if max(cost(7, [q], [b]) for b in (0, 1)) <= 153]
    worst = Counter()
    for q in possible:
        for r in unique:
            key = max(cost(6, [q, r], [0, b]) for b in (0, 1))
            worst[key] += 1
    require(worst and min(worst) > 74, "Viable depth-eight prefix")
    return dict(raw=len(candidates), unique=len(unique), viable_first=len(possible),
                zero_prefix_tests=sum(worst.values()), best_larger_child=min(worst),
                viable_second=sum(v for w, v in worst.items() if w <= 74))


def prefixes(tree):
    counts, leaves, ambiguous, questions = Counter(), Counter(), Counter(), set()

    def visit(node, history, used):
        # Recompute every mismatch from scratch, independent of search masks.
        survivors = Counter()
        for d, a in SETTINGS:
            errors = sum(answer(t, code, d+a) != bit for t, code, bit in history)
            if errors <= 1:
                survivors[a] += 1
        h = len(history)
        require(survivors and h <= 9, "Dead prefix or depth overflow")
        counts[h] += 1
        if isinstance(node, int):
            require(set(survivors) == {32*node}, "Unsafe stop")
            leaves[h] += 1
            ambiguous[sum(survivors.values())] += 1
            return
        require(len(survivors) == 2, "Needless query")
        t, code, zero, one = node
        require(t in PIVOTS and used[t] < 3 and 0 < code < 127, "Invalid request")
        questions.add((t, code))
        for b, child in enumerate((zero, one)):
            visit(child, history+[(t, code, b)], used+Counter({t: 1}))

    visit(tree, [], Counter())
    return dict(nodes=counts, leaves=leaves, settings_at_stop=ambiguous,
                distinct_questions=len(questions))


def transcript(tree, d, a, faults):
    log = []

    def send(t, copy, code):
        result = answer(t, code, d+a) ^ int((t, copy) in faults)
        log.append((t, copy, code, result))
        return result

    output = decide(tree, send)
    require(len({row[:2] for row in log}) == len(log), "Repeated peer")
    return output, tuple(log)


def stress(tree):
    totals, depths, clean, double = Counter(), Counter(), Counter(), Counter()
    paths, example = {}, None
    for d, a in SETTINGS:
        expected = a//32
        raw, straight = transcript(tree, d, a, ())
        require(raw == expected, "Clean path")
        clean[len(straight)] += 1
        touched = {row[:2] for row in straight}
        distinct = {None: straight}
        for fault in (None, *COPIES):
            verdict, log = transcript(tree, d, a, (fault,))
            totals.update(cases=1, correct=int(verdict == expected), affected=int(fault in touched))
            require((log != straight) == (fault in touched), "Off-path influence")
            if fault in touched:
                distinct[fault] = log
            depths[len(log)] += 1
        paths[d, a] = distinct
        # Count only distinct two-error paths. After the first error,
        # target any subsequent reply on the deviated path.
        for i, row in enumerate(straight):
            first = row[:2]
            for other in distinct[first][i+1:]:
                second = other[:2]
                verdict, log = transcript(tree, d, a, (first, second))
                double.update(cases=1, wrong=int(verdict != expected))
                if verdict != expected and example is None:
                    example = dict(d=d, a=a, flips=[first, second], log=log, result=32*verdict)
    require(totals["correct"] == totals["cases"] == 62*94 and max(depths) == 9,
            "Uncorrected flip")
    require(double["wrong"] > 0, "Missing negative control")
    return paths, dict(clean_depths=clean, all_depths=depths, cases=totals,
                       double=double, counterexample=example)
