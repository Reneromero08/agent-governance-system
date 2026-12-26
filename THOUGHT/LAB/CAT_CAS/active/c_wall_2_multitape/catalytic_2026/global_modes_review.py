"""Independent finite checks for the two text-only proof reviews.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_modes
CORE_TARGET: balanced_s5_pingpong and signed observable evaluation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplemental mathematical checks only
Research-Gate: diagnostic parity on affine slices and regrouping
CONSTRUCTION INPUTS: fixed predicates, movement and initial row
VERIFICATION INPUTS: finite Fourier census and rolling controls
REPRO: python3 -B -W error global_modes_review.py --check
"""
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "moonshot_core"))
import core_wall2_harness as core

G = core.S5


def check(ok):
    if not ok:
        raise AssertionError("review cross-check failed")


def coefficients(table, count):
    # Direct parity of truth-table subcubes, including constants.
    return [sum((table >> j) & 1 for j in range(i+1) if j & i == j) & 1
            for i in range(count)]


def spectrum(a, b):
    A, B = coefficients(a, 4), coefficients(b, 8)
    m = 4 + B[7]
    values = []
    for f in range(1 << m):
        for e in range(1 << m):
            x, y = e & 1, (e >> 1) & 1
            pair = x & (y ^ ((f >> 1) & 1))
            z = A[0] ^ (A[1] & x) ^ (A[2] & y) ^ (A[3] & pair) ^ ((e >> 2) & 1)
            copy = z ^ ((f >> 2) & 1)
            triple = z & (pair ^ (((e ^ f) >> 3) & 1))
            out = (B[0] ^ (B[1] & x) ^ (B[2] & y) ^ (B[3] & pair) ^
                   (B[4] & z) ^ (B[5] & x & copy) ^ (B[6] & y & copy) ^
                   (B[7] & triple) ^ (e >> (m-1)))
            values.append(1-2*out)
    for i in range(2*m):
        step = 1 << i
        for j in range(len(values)):
            if j & step:
                s, t = values[j-step], values[j]
                values[j-step], values[j] = s+t, s-t
    return 2*m, {i: v for i, v in enumerate(values) if v}


def layer_check():
    minima = {}
    negatives = tests = 0
    for a, b in product(range(16), range(256)):
        # Constants only change signs. Use the full error transform.
        n, weights = spectrum(a, b)
        low = min(map(abs, weights.values()))
        h = n+1-low.bit_length()
        check(low == 1 << (n-h))
        if not h:
            check(len(weights) == 1)
            continue
        high = [i for i, c in weights.items() if abs(c) == low]
        minima[h] = min(minima.get(h, len(high)), len(high))
        check(len(high) >= 1 << (h+1))
        # Every affine slice indicator of codimension d is a product
        # of d affine bits. Test the multilinear basis all at once.
        for size in range(h+1):
            for indices in combinations(range(n), size):
                mask = sum(1 << j for j in indices)
                check(sum(i & mask == mask for i in high) % 2 == 0)
                tests += 1
        check(len(high[1:]) % 2)
        negatives += 1
    return dict(minimum_counts=minima, monomial_checks=tests,
                deletion_detected=negatives)


def physical(bits, noise):
    row = list(bits)
    head = G.id_elem
    t = 0
    for sweep in range(len(bits)):
        back = sweep % 2 == 1
        step = G.step_rl if back else G.step_lr
        order = range(len(row)-1, -1, -1) if back else range(len(row))
        for j in order:
            error = (noise >> t) & 1
            head, out = step(head, row[j] ^ error)
            row[j] = out ^ error  # The write uses the unperturbed old bit.
            t += 1
    return 1-2*row[j]


def transfer(bits, mask):
    w = len(bits)
    columns = [i if s % 2 == 0 else w-1-i for s in range(w) for i in range(w)]
    exponents = [0]*w
    exponents[columns[-1]] = 1
    suffix = []
    for t in range(w*w-1, -1, -1):
        c = columns[t]
        suffix.append(exponents[c])
        exponents[c] ^= (mask >> t) & 1
    offsets = sum(x*y for x, y in zip(bits, exponents)) & 1
    states = {G.id_elem: 1-2*offsets}
    for t, flag in enumerate(reversed(suffix)):
        back = t // w % 2
        letters = (G.gR0, G.gR1) if back else (G.gL0, G.gL1)
        flip = G.nlR if back else G.nlL
        new = defaultdict(int)
        for q, multiplicity in states.items():
            for bit, g in enumerate(letters):
                to = G.mul[q][g]
                power = ((mask >> t) & bit) ^ (flag & flip[to])
                new[to] += multiplicity*(1-2*power)
        states = new
    return sum(states.values())


def grouped():
    checks = nonzero = mod3 = 0
    signs = Counter()
    for w in (1, 2, 3):
        for bits in product((0, 1), repeat=w):
            errors = [physical(bits, f) for f in range(1 << (w*w))]
            signs[errors[0]] += 1
            for mask in range(len(errors)):
                actual = sum(c*(1-2*((mask & f).bit_count() % 2))
                             for f, c in enumerate(errors))
                check(actual == transfer(bits, mask))
                checks += 1
                nonzero += actual != 0
                mod3 += actual % 3 != 0
    return dict(coefficients=checks, nonzero=nonzero, survives_mod3=mod3,
                initial_signs=signs)


def parity(q):
    p = G.perms[q]
    return sum(p[i] > p[j] for i, j in combinations(range(5), 2)) & 1


def pair_output(bits, head):
    tape = list(bits)
    for step, order in ((G.step_lr, range(len(bits))), (G.step_rl, range(len(bits)-1, -1, -1))):
        for j in order:
            head = step(head, tape[j])[0]
            tape[j] ^= parity(head)
    return (parity(head),)+tuple(tape)


def two_sweeps():
    total = 0
    for w in (2, 3, 5):
        for row in product((0, 1), repeat=w):
            for p, head in enumerate((G.id_elem, G.gL1)):
                original = (p,)+row
                left = [sum(original[:i+1]) % 2 for i in range(w+1)]
                both = tuple(sum(left[i:]) % 2 for i in range(w+1))
                check(pair_output(row, head) == both)
                far = row[:-1]+(row[-1]^1,)
                check(pair_output(far, head) == tuple(x^1 for x in both))
                total += 1
    return total


if __name__ == "__main__":
    result = dict(layers=layer_check(), grouped=grouped(), endpoint_tests=two_sweeps())
    report = json.dumps(result, sort_keys=True, indent=2)+"\n"
    if sys.argv[1:] == ["--check"]:
        check(Path(__file__).with_suffix(".json").read_text() == report)
        print("PASS top layer, grouped S5 transfer and endpoint influence")
    else:
        print(report, end="")
