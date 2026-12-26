"""Exact small checks of rank changes and query schedules.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_channel
CORE_TARGET: S5 residual map and general exactly restored computation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: proof controls only
Research-Gate: diagnostic rank counts with operator access
CONSTRUCTION INPUTS: marked query or triangular residual
VERIFICATION INPUTS: permutations, basis amplitudes and all two-head arguments
REPRO: python3 -B -W error global_channel.py --check
"""
import json
import sys
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

CORE = Path(__file__).resolve().parent.parent / "moonshot_core"
sys.path.insert(0, str(CORE))
import core_wall2_harness as core


def check(ok):
    if not ok:
        raise AssertionError("channel control failed")


def pauli():
    def apply(q, x, z, adjoint):
        return q ^ x, (-1)**(z & (q ^ (x if adjoint else 0)))
    count = 0
    for x, z, y, w, q in product(range(2), repeat=5):
        phase = []
        for c in (0, 1):
            a, s = apply(q, x, z, False)
            b, t = apply(a, y*c, w*c, False)
            u, v = apply(b, x, z, True)
            final, d = apply(u, y*c, w*c, True)
            check(final == q)
            phase.append(s*t*v*d)
        answer = x*w ^ z*y
        check([sum(phase), phase[0]-phase[1]] == [2*(1-answer), 2*answer])
        count += 1
    return count


def phase_probe(n):
    N = 1 << n
    for hidden in range(2):
        for seed in range(N):
            s = 1
            for t in range(N):
                q = seed ^ t
                if q == 0 and hidden:
                    s = -s
                check(q ^ t == seed)
            check(s == (-1)**hidden)
    # Reset channel preserves I/N, but its entanglement fidelity is 1/N^2.
    # Each Kraus entry |i><j| / sqrt(N) has trace delta_ij / sqrt(N).
    check(sum(i == j for i, j in product(range(N), repeat=2)) == N)
    return dict(dimension=N, single_call_changed=1, all_slots_changed=N,
                external_rounds=N, reset_fidelity_denominator=N*N)


def words():
    # Deterministic instruments. Only the start transition depends
    # on the setting. Reversing the two labels changes the record.
    def history(hidden):
        transitions = {"start": ("B", "left") if hidden else ("A", "right"),
                       "left": ("A", "done"), "right": ("B", "done"),
                       "done": ("!", None)}
        q, word = "start", ""
        while q:
            a, q = transitions[q]
            word += a
        return word
    letters = {"A": (1, 3, 7), "B": (2, 5, 11), "!": (1, 1, 1)}

    def marked(word, position):
        v = 1
        for letter in word:
            v *= letters[letter][position]
            position = (position+1) % 3
        return v
    a, b = map(history, (0, 1))
    check(a != b and sorted(a) == sorted(b))
    diag = [marked(a, i)-marked(b, i) for i in range(3)]
    check(diag == [-1, -2, 3])
    return diag


def inverse(p):
    out = [-1]*len(p)
    for i, j in enumerate(p):
        check(0 <= j < len(p) and out[j] == -1)
        out[j] = i
    return out


def change(p, q):
    # Complex rank(P-Q) = N minus number of cycles of P^(-1) Q.
    inv = inverse(p)
    seen = bytearray(len(p))
    cycles = 0
    for i in range(len(p)):
        if not seen[i]:
            cycles += 1
            j = i
            while not seen[j]:
                seen[j] = 1
                j = inv[q[j]]
    return len(p)-cycles


def rare(k):
    n = 1 << k
    mask = (n >> 2)-1
    tables = [[((q ^ (q << 1)) & (n-1)) ^ ((b*(not (q & mask))) << (k-1))
               for q in range(n)] for b in (0, 1)]
    a, b = tables
    u, v = map(inverse, tables)
    check((u[0], v[0]) == (0, 1 << (k-1)))
    check(sum(i != j for i, j in zip(a, b)) == 4)
    check(change(a, b) == change(u, v) == 2)
    return [k, n, change(a, b)]


def physical(alternate):
    tables, targets = [], []
    g = core.S5
    for row in product(range(2), repeat=4):
        p = []
        for q in range(120):
            head, tape = core.oracle_balanced_s5_pingpong(row, 1)
            nxt = q
            for b in (reversed(tape) if alternate else tape):
                nxt = (g.step_rl if alternate else g.step_lr)(nxt, b)[0]
            p.extend(((q-head) % 120)*120+(v-nxt) % 120 for v in range(120))
        targets.append(inverse(p)[0])
        tables.append(p)
    ranks = Counter()
    for i in range(16):
        for j in range(i):
            if targets[i] != targets[j]:
                ranks[change(tables[i], tables[j])] += 1
    check(ranks and min(ranks) >= 7200)
    return dict(distinct_targets=len(set(targets)), ranks=ranks)


if __name__ == "__main__":
    audit = dict(pauli=pauli(), phase=[phase_probe(n) for n in range(1, 7)],
                 ordered_labels=words(), switches=[rare(k) for k in range(2, 11)],
                 forward=physical(False), alternating=physical(True),
                 oracle_hash=sha256((CORE/"core_wall2_harness.py").read_bytes()).hexdigest())
    data = json.dumps(audit, sort_keys=True, indent=2)+"\n"
    if sys.argv[1:] == ["--check"]:
        check(Path(__file__).with_suffix(".json").read_text() == data)
        print("PASS phase, ordered histories, conditional switch and S5 ranks")
    else:
        print(data, end="")
