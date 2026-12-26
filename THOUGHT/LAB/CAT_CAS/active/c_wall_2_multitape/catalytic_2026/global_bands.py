"""A reversible cell with the same tile cycles and a small observable.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_bands
CORE_TARGET: balanced_s5_pingpong and helical variation
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: modified predicate for the topological inference only
Research-Gate: diagnostic band composition, winding and restoration
CONSTRUCTION INPUTS: row, head, direction schedule and sweep count
VERIFICATION INPUTS: rolling simulation and original cell law
REPRO: python3 -B -W error global_bands.py --check
"""
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "moonshot_core"
sys.path.insert(0, str(CORE))
import core_wall2_harness as core

G = core.S5


def check(ok):
    if not ok:
        raise AssertionError("band verification")


def parity(head):
    p = G.perms[head]
    return sum(p[i] > p[j] for i in range(5) for j in range(i+1, 5)) % 2


def cells():
    out = []
    for step in (G.step_lr, G.step_rl):
        images = set()
        slopes = [0, 0]
        for head in range(120):
            slopes[step(head, 0)[1] ^ step(head, 1)[1]] += 1
            for bit in (0, 1):
                new = step(head, bit)[0]
                written = bit ^ parity(new)
                check((parity(new), written) == (parity(head) ^ bit, parity(head)))
                images.add((new, written))
        check(len(images) == 240 and min(slopes) > 0)
        out.append(dict(distinct_cells=len(images), original_write_slopes=slopes))
    return out


def rolling(initial, head, sweeps, wrap, original):
    row = list(initial)
    for s in range(sweeps):
        reverse = s % 2 and not wrap
        step = G.step_rl if reverse else G.step_lr
        for i in range(len(row)):
            j = len(row)-1-i if reverse else i
            head, written = step(head, row[j])
            row[j] = written if original else row[j] ^ parity(head)
    return head, tuple(row)


def implicit(initial, start, sweeps, wrap):
    """Scalar matrix entries only. The harness collects the output tuple."""
    w = len(initial)
    end = sweeps*w

    def address(t):
        s, i = divmod(t, w)
        back = (s % 2 == 1) and not wrap
        return (w-1-i if back else i), back

    def entry(lo, hi, dst, src):
        if hi == lo:
            return int(dst == src)
        if hi == lo+1:
            j, _ = address(lo)
            if dst == w:
                return int(src == w or src == j)
            if dst == j:
                return int(src == w)
            return int(src == dst)
        mid = (lo+hi)//2
        value = 0
        for k in range(w+1):
            if entry(mid, hi, dst, k):
                value ^= entry(lo, mid, k, src)
        return value

    def coordinate(t, dst):
        value = 0
        for src in range(w+1):
            if entry(0, t, dst, src):
                value ^= parity(start) if src == w else initial[src]
        return value

    head = start
    for t in range(end):
        j, back = address(t)
        bit = coordinate(t, j)
        if back:
            letter = G.gR1 if bit else G.gR0
        else:
            letter = G.gL1 if bit else G.gL0
        head = G.mul[head][letter]
    check(parity(head) == coordinate(end, w))
    return head, tuple(coordinate(end, i) for i in range(w))


def handoff():
    def child(answer, loan):
        loan ^= answer
        recovered = loan ^ answer
        return answer, recovered

    success = stale_failed = 0
    for seed, answer in product(range(2), repeat=2):
        current = seed ^ 1
        reply, returned = child(answer, current)
        check(reply == answer and (returned ^ 1) == seed)
        success += 1
        # Incorrect replacement of the live register with the old seed.
        _, stale = child(answer, seed)
        check(stale ^ 1 != seed)
        stale_failed += 1
    return dict(live_restored=success, stale_replacement_failed=stale_failed)


def panel(wrap):
    summary = []
    for w in (2, 3, 5):
        rows = product((0, 1), repeat=w) if w < 5 else [(0, 0, 1, 0, 0), (1, 0, 1, 1, 0)]
        count = wrong = oracle = 0
        for initial in rows:
            for start, sweeps in product((G.id_elem, G.gL1), (2, 3) if w < 5 else (2,)):
                args = (initial, start, sweeps, wrap)
                expected = rolling(*args, original=False)
                check(implicit(*args) == expected)
                count += 1
                original = rolling(*args, original=True)
                if not wrap and start == G.id_elem:
                    check(original == core.oracle_balanced_s5_pingpong(initial, sweeps))
                    oracle += 1
                wrong += original != expected
        check(wrong > 0)
        summary.append(dict(width=w, exact_modified=count, different_from_original=wrong,
                            original_oracle_replays=oracle))
    return summary


if __name__ == "__main__":
    results = dict(cells=cells(), bidirectional=panel(False), helical=panel(True),
                   handoff=handoff(),
                   core_sha256=sha256((CORE/"core_wall2_harness.py").read_bytes()).hexdigest())
    receipt = json.dumps(results, sort_keys=True, indent=2)+"\n"
    if sys.argv[1:] == ["--check"]:
        check((HERE/"global_bands.json").read_text() == receipt)
        print("PASS reversible control, full outputs, non-transfer and loan handoff")
    else:
        print(receipt, end="")
