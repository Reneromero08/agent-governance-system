"""Derive the two contrast directions and reconstruct them after one bad reading.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify274.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish spatial drift from a detector fault with one arbitrary reading
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived odd Picard fits and prior windows only
OFF-FRAME: calibrated log channels and synthetic interventions on the same measurements
"""
from itertools import product
import json
import sys


def guard(event, args):
    if event in {"open", "exec", "compile", "input", "builtins.input"} or event.startswith(
        ("os.", "socket.", "ctypes.", "subprocess.", "import")
    ):
        raise PermissionError(event)


def solve():
    # Four latent coordinates C7, C8, b7, b8. A switch reverses the
    # difference between the two optical outputs but keeps detector labels.
    matrix = []
    for h, s in product((0, 1), (1, -1)):
        row = [0]*4
        row[h], row[2+h] = s, 1
        matrix.append(row)
    def eliminate(pair):
        answers = []
        for coeff in product((-1, 0, 1), repeat=len(matrix)):
            effect = [sum(c*x for c,x in zip(coeff, col)) for col in zip(*matrix)]
            target = [0]*4
            target[pair] = effect[pair]
            target[pair+1] = -effect[pair]
            if target == effect and effect[pair] > 0:
                answers.append((coeff, effect))
        if len(answers) != 1:
            raise ArithmeticError("No unique orientation")
        coeff, effect = answers[0]
        return dict(signs=coeff, effect=effect, divisor=effect[pair])
    laws = [eliminate(j) for j in (0, 2)]
    support = [i for i in range(4) if any(law["signs"][i] for law in laws)]
    # Robust fixed schedule must retain every required setting after two
    # deletions, one blamed on each possible explanation.
    fixed = min((sum(reps), reps) for reps in product(range(4), repeat=4)
                if all(reps[i] > 2 for i in support))
    return dict(matrix=matrix, laws=laws, fixed=fixed)


def contrast(x, y):
    # Borrow a raw log word and uncompute after copying the contrast.
    raw = x
    x -= y
    result = x
    x += y
    if x != raw:
        raise ArithmeticError("Restoration")
    return result


def intervals(rows, signs, e):
    # An independent log pair gives one contrast with radius e. For each
    # admissible deletion, the four unknown noiseless readings form a box.
    ranges = []
    for i, obs in enumerate(rows):
        for j in range(len(obs)):
            low = high = 0
            for k, (s, seq) in enumerate(zip(signs, rows, strict=True)):
                left = seq[:j]+seq[j+1:] if i == k else seq
                lo, hi = max(left)-e, min(left)+e
                if lo > hi:
                    break
                low += lo if s == 1 else -hi
                high += hi if s == 1 else -lo
            else:
                ranges.append((low, high))
    if not ranges:
        raise ValueError("outside the single-substitution model")
    return min(lo for lo,_ in ranges), max(hi for _,hi in ranges)


def observe(read, laws, e, force=False):
    # read(i) returns two integer log words. No truth, label or fault index.
    rows = [[contrast(*read(i)) for _ in range(2)] for i in range(4)]
    def bounds():
        return tuple(intervals(rows, law["signs"], e) for law in laws)
    first = bounds()
    j = None
    if force or any(hi-lo > 8*e for lo,hi in first):
        j = max(range(4), key=lambda i:abs(rows[i][0]-rows[i][1]))
        rows[j].append(contrast(*read(j)))
    final = bounds() if j is not None else first
    if any(hi-lo > 8*e for lo,hi in final):
        raise ArithmeticError("Width theorem violated")
    return final, j


if __name__ == "__main__":
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        raise SystemExit("Require -I -S -B")
    sys.addaudithook(guard)
    print(json.dumps(solve(), indent=2))
