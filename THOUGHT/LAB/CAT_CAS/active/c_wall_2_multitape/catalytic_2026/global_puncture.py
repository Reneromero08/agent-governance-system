"""Verify zero-free Boolean point evaluation and the oracle lower bound.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_puncture
CORE_TARGET: uniform computation and balanced_s5_pingpong
BRANCH_STATUS: OPEN
OFF_MOONSHOT: oracle and degree checks, no general space claim
Research-Gate: diagnostic exact answer extraction and degree barrier
CONSTRUCTION INPUTS: physical bit tape, degree bound, scalar call
VERIFICATION INPUTS: truth tables, direct sweeps and reference monomials
REPRO: python3 -B -W error global_puncture.py --check
"""
import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random

CORE = Path(__file__).resolve().parent.parent / "moonshot_core"
sys.path.insert(0, str(CORE))
import core_wall2_harness as core

G = core.S5


def require(test):
    if not test:
        raise AssertionError("punctured evaluation")


def extract(tape, r, query):
    """Bit-level schedule. query returns its argument unchanged."""
    n = len(tape)
    require(0 <= r < n)
    total = 0
    for v in range(r+1):
        shift = v+1
        # Retain v+1 high bits. There are r-v free multiplier bits.
        saved = 0
        for i in range(v, -1, -1):
            saved = (saved << 1) | tape[n-shift+i]
        for i in range(n-1, v, -1):
            tape[i] = tape[i-shift]
        for i in range(shift):
            tape[i] = int(i == v)
        for suffix in range(1 << (r-v)):
            for i in range(n-1, v, -1):
                for j in range(1, min(r-v, i-v)+1):
                    if suffix >> (j-1) & 1:
                        tape[i] ^= tape[i-j]
            total ^= query(tape)
            for i in range(v+1, n):
                for j in range(1, min(r-v, i-v)+1):
                    if suffix >> (j-1) & 1:
                        tape[i] ^= tape[i-j]
        for i in range(n-shift):
            tape[i] = tape[i+shift]
        for i in range(shift):
            tape[n-shift+i] = (saved >> i) & 1
    return total


def number(tape):
    return sum(x << i for i, x in enumerate(tape))


def bits(seed, n):
    return [(seed >> i) & 1 for i in range(n)]


def degrees(table, n, width):
    a = list(table)
    for j in range(n):
        for i in range(1 << n):
            if (i >> j) & 1:
                a[i] ^= a[i ^ (1 << j)]
    return [max((i.bit_count() for i, c in enumerate(a) if c >> j & 1), default=0)
            for j in range(width)]


def monomials(x, n, r):
    return sum(1 << i for i in range(1 << n) if i.bit_count() <= r and i & x == i)


def independent_minima():
    out = {}
    for n in range(1, 5):
        bounds = []
        for r in range(n):
            # Subsets of nonzero arguments. XOR their evaluation rows.
            coords = [monomials(i, n, r) for i in range(1, 1 << n)]
            best = 1 << n
            span = [0]
            for subset in range(1, 1 << len(coords)):
                pivot = subset & -subset
                value = span[subset ^ pivot] ^ coords[pivot.bit_length()-1]
                span.append(value)
                if value == 1:
                    best = min(best, subset.bit_count())
            require(best == (1 << (r+1))-1)
            bounds.append(best)
        out[n] = bounds
    return out


def check_cubes():
    record = Counter()
    for n in range(1, 8):
        tables = ([(t, degrees([(t >> i) & 1 for i in range(1 << n)], n, 1)[0])
                   for t in range(1 << (1 << n))] if n <= 3 else [])
        for r in range(n):
            rows = [monomials(i, n, r) for i in range(1 << n)]
            for seed in range(1 << n):
                tape = bits(seed, n)
                seen = []

                def verifier(values):
                    x = number(values)
                    require(x != 0)
                    seen.append(x)
                    return rows[x]

                require(extract(tape, r, verifier) == 1 and number(tape) == seed)
                require(len(set(seen)) == len(seen) == (1 << (r+1))-1)
                record["restored"] += 1
                record["nonzero_calls"] += len(seen)
                record["monomial_values"] += sum(i.bit_count() <= r for i in range(1 << n))
                record["uncorrected_tape_changes"] += sum(i != seed for i in seen)
                # Every one-point deletion fails on the constant function.
                require(len(seen) % 2 == 1)
                record["deletion_failures"] += len(seen)
                # At degree r+1 the product of the low r+1 bits gives 1, not 0.
                mask = (1 << (r+1))-1
                require(sum(x & mask == mask for x in seen) % 2 == 1)
                record["degree_plus_one_failures"] += 1
                selection = sum(1 << i for i in seen)
                require(selection & 1 == 0)
                record["hidden_origin_pairs"] += 1
                for t, d in tables:
                    ok = (selection & t).bit_count() % 2 == t & 1
                    if d <= r:
                        require(ok)
                        record["promised"] += 1
                    else:
                        record["outside"] += 1
                        record["outside_wrong"] += not ok
    return record


def sweeps(row, q, offsets, alternate):
    tape = list(row)
    for j, a in enumerate(offsets):
        if q < 120:
            back = alternate and j % 2
            for i in range(len(row)):
                pos = len(row)-1-i if back else i
                bit = tape[pos]
                letter = ((G.gR0, G.gR1) if back else (G.gL0, G.gL1))[bit]
                q = G.mul[q][letter]
                tape[pos] ^= (G.nlR if back else G.nlL)[q]
        q = (q+a) % 128
    return q, tuple(tape)


def core_audit():
    rng = Random(20261207)
    panel = []
    for w in (8, 16, 32, 64, 128):
        for _ in range(2):
            row = [rng.randint(0, 1) for _ in range(w)]
            expected = core.oracle_balanced_s5_pingpong(row, w)
            require(sweeps(row, 0, [0]*w, True) == expected)
            panel.append([w, expected[0], number(expected[1])])
    return panel


def seam_census():
    results = {}
    for word, start in (("1010", 0), ("01001", G.gL1), ("11111", 0), ("100101", 0)):
        row = tuple(map(int, word))
        target = sweeps(row, start, (0,), False)[0]

        def one(values):
            q = start
            for bit in row:
                q = G.step_lr(q, bit)[0]
            require(number(values) != 0)
            return (q+number(values)) % 128

        for seed in range(128):
            tape = bits(seed, 7)
            require(extract(tape, 6, one) == target and number(tape) == seed)
        result = {"first": target}
        for alt in (False, True):
            table = [sweeps(row, start, (x % 128, x >> 7), alt)[0] for x in range(1 << 14)]
            result["alternating" if alt else "forward"] = degrees(table, 14, 7)
        results[word] = result
    return results


def witness():
    # A term can be discarded with its identical partner before any later
    # choices, even when the later branches leave the all-ones tape.
    support = {24}
    stages = []
    for a, b in ((0, 118), (0, 74), (50, 104)):
        counts = Counter()
        for h in support:
            for residue in (a, b):
                start = (h+residue) % 128
                require(start < 120)
                q, x = G.step_lr(start, 1)
                require(x == 1 and G.step_lr(q, 1) == (start, 1))
                counts[q] += 1
        support = {q for q in counts if counts[q] % 2}
        stages.append(sorted(support))
    require(stages == [[0, 74], [24, 98], [24, 98]])
    for q in range(120):
        changed = False
        for _ in range(4):
            q, out = G.step_rl(q, 1)
            changed |= out == 0
        require(changed)
    results = []
    for w, k in ((5, 5), (9, 9), (11, 11), (17, 8), (35, 10)):
        row = (1,)*w
        answers = []
        for alt in (False, True):
            xor = 0
            for t in range(1 << (k-1)):
                pairs = [(0, 118), (0, 74)]+[(50, 104)]*(k-3)
                offsets = [p[(t >> i) & 1] for i, p in enumerate(pairs)]+[0]
                xor ^= sweeps(row, 0, offsets, alt)[0]
            answers.append(xor)
        require(answers[0] == 122)
        results.append(dict(width=w, sweeps=k, forward_xor=answers[0], alternate_xor=answers[1]))
    return dict(support=stages, panels=results)


if __name__ == "__main__":
    report = dict(cubes=check_cubes(), minima=independent_minima(),
                  core=core_audit(), seam=seam_census(), witness=witness(),
                  oracle_hash=sha256((CORE/"core_wall2_harness.py").read_bytes()).hexdigest())
    data = json.dumps(report, sort_keys=True, indent=2)+"\n"
    if sys.argv[1:] == ["--check"]:
        require(Path(__file__).with_suffix(".json").read_text() == data)
        print("PASS zero-free point recovery", report["cubes"])
    else:
        print(data, end="")
