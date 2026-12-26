"""Contraction audit and an in-place triangular permutation of S5 heads.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_seam
CORE_TARGET: balanced_s5_pingpong and the CatOS all-forward band
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: full exposure is pruned, arbitrary residuals are computable
Research-Gate: diagnostic exact permutation and impossibility of physical convergence
CONSTRUCTION INPUTS: public row, direction, incoming head, arbitrary residue bank
VERIFICATION INPUTS: independent row sweep, image counts and fixed-point checks
REPRO: python3 -B -W error global_seam.py --check
"""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys

CORE = Path(__file__).resolve().parent.parent / "moonshot_core"
sys.path.insert(0, str(CORE))
import core_wall2_harness as core

G = core.S5
LETTER = (G.gL0, G.gL1)
INV = tuple(G.mul[g].index(G.id_elem) for g in LETTER)


def check(ok):
    if not ok:
        raise AssertionError("seam audit")


def flip(q):
    return G.nlL[q] if q < 120 else 0


def column(q, bit):
    to = G.mul[q][LETTER[bit]] if q < 120 else q
    return to, bit ^ flip(to)


def uncolumn(q, out):
    bit = out ^ flip(q)
    return (G.mul[q][INV[bit]] if q < 120 else q), bit


def permute(bank, row, start, modulus, inverse, skip_undo=False):
    """Only bank is mutable data. No row copy, prefix array or tape backup."""
    work = 0
    k = len(bank)
    for j in (range(k) if inverse else range(k-1, -1, -1)):
        top = start
        for raw in row:
            bit = raw
            top, bit = column(top, bit)
            for i in range(j):
                bank[i], bit = column(bank[i], bit)
            # Erase the terminal bit using only the updated heads and input.
            for i in range(j-1, -1, -1):
                bit ^= flip(bank[i])
            bit ^= flip(top) ^ raw
            check(bit == 0)
            work += j+1
        head = bank[j-1] if j else top
        bank[j] = (bank[j] + (head if inverse else -head)) % modulus
        if not skip_undo:
            for raw in reversed(row):
                bit = raw ^ flip(top)
                for i in range(j):
                    bit ^= flip(bank[i])
                for i in range(j-1, -1, -1):
                    bank[i], bit = uncolumn(bank[i], bit)
                top, bit = uncolumn(top, bit)
                bit ^= raw
                check(bit == 0)
                work += j+1
            check(top == start)
    return work


def direct(row, start, args, modulus, alternating=False, inverse=False):
    """Audit oracle. Roll the row explicitly and process heads in sweep order."""
    tape = list(row)
    out = []
    q = start
    for t, a in enumerate(args):
        backward = alternating and t % 2
        if q < 120:
            step = G.step_rl if backward else G.step_lr
            for c in (range(len(tape)-1, -1, -1) if backward else range(len(tape))):
                q, tape[c] = step(q, tape[c])
        if inverse:
            q = (q+a) % modulus
            out.append(q)
        else:
            out.append(q)
            q = a
    return tuple(out)


def contraction(row, start, alternating):
    def image(q):
        return direct(row, start, q, 120, alternating)
    truth = direct(row, start, (0, 0), 120, alternating, True)
    counts = Counter()
    balls = Counter()
    pairs = set()
    residuals = set()
    for q in product(range(120), repeat=2):
        m = image(q)
        check(m[0] == truth[0] and image(m) == truth)
        counts[m] += 1
        pairs.add((m, q[1]))
        residual = tuple((a-b) % 120 for a, b in zip(q, m))
        residuals.add(residual)
        check(direct(row, start, residual, 120, alternating, True) == q)
        balls[sum(a == b for a, b in zip(q, truth))] += 1
    check(len(counts) == 120 and set(counts.values()) == {120})
    check(len(pairs) == len(residuals) == 14400)
    check(balls == {0: 119**2, 1: 238, 2: 1})
    # A strictly triangular constant map drops the immediate-head action.
    # Keeping the same suffix no longer distinguishes all starting states.
    control = {(truth, q[1]) for q in product(range(120), repeat=2)}
    check(len(control) == 120)
    return dict(alternating=alternating, width=len(row), fixed=truth,
                images=[14400, len(counts), 1], with_suffix=len(pairs),
                constant_with_suffix=len(control), agreement=balls,
                residuals=len(residuals))


def permutation_audit(row, start, k, modulus):
    if k == 2:
        seeds = product(range(modulus), repeat=k)
    else:
        seeds = [(0,)*k, (modulus-1,)*k, tuple((37*i+13) % modulus for i in range(k))]
    results = Counter()
    truth = direct(row, start, (0,)*k, 120, inverse=True)
    for seed in seeds:
        bank = list(seed)
        for inverse in (True, False):
            work = permute(bank, row, start, modulus, inverse)
            check(work == len(row)*k*(k+1))
            if inverse:
                expected = direct(row, start, seed, modulus, inverse=True)
                check((tuple(bank) == truth) == (not any(seed)))
                results["complete_hits"] += tuple(bank) == truth
            else:
                m = direct(row, start, seed, modulus)
                expected = tuple((a-b) % modulus for a, b in zip(seed, m))
            check(tuple(bank) == expected)
            check(permute(bank, row, start, modulus, not inverse) == work)
            check(tuple(bank) == seed)
            results["round_trips"] += 1
        permute(bank, row, start, modulus, True, skip_undo=True)
        permute(bank, row, start, modulus, False)
        results["skip_failed"] += tuple(bank) != seed
        results["seeds"] += 1
    check(results["complete_hits"] == 1)
    if k == 2:
        # Omitting the inverse leaves the first slot right-multiplied
        # by the second sweep's letter product. Spare codes are fixed.
        multiplier = direct(row, start, (0, 0), modulus)[1]
        check(results["skip_failed"] == (120*modulus if multiplier else 0))
        results["second_multiplier"] = multiplier
    return dict(width=len(row), k=k, modulus=modulus, **results)


def words():
    for q, bit in product(range(128), range(2)):
        check(uncolumn(*column(q, bit)) == (q, bit))
    starts = {G.id_elem}
    for _ in range(13):
        starts = {G.step_lr(q, i)[0] for q in starts for i in (0, 1)}
    check(len(starts) == 120)
    for q in starts:
        for bit in (0, 1):
            h = q
            for i in range(5):
                h = G.step_lr(h, bit)[0]
                if i == 1:
                    check(h == (q if bit else G.mul[G.mul[q][G.gL0]][G.gL0]))
            check(h == (G.mul[q][G.gL1] if bit else q))
    return len(starts)


def main():
    c, p = [], []
    for row, start in (((1, 0, 1, 0), G.id_elem), ((0, 1, 0, 0, 1), G.gL1)):
        c.extend(contraction(row, start, alt) for alt in (False, True))
        p.extend(permutation_audit(row, start, 2, s) for s in (120, 128))
    for k, s in product((1, 3, 7), (120, 128)):
        p.append(permutation_audit((0, 1, 1, 0, 1, 0, 1), G.gL1, k, s))
    totals = {name: sum(r[name] for r in p) for name in
              ("seeds", "round_trips", "complete_hits", "skip_failed")}
    result = dict(core_sha256=sha256((CORE/"core_wall2_harness.py").read_bytes()).hexdigest(),
                  starts=words(), contraction=c, permutation=p, totals=totals)
    report = json.dumps(result, sort_keys=True, indent=2)+"\n"
    if sys.argv[1:] == ["--check"]:
        check(Path(__file__).with_suffix(".json").read_text() == report)
        print("PASS seam images, suffix, residuals, words and exact round trips", totals)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
