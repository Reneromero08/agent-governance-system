"""Build six fixed reversible gates. Their only access to x is five XORs.

FRAME: calibration
CONSTRUCTION INPUTS: generated columns and solved readout tables
VERIFICATION INPUTS: all 1024 words, dirty starts and output bits
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate register maps from parity obstructions on C-Wall 3
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-call binary linear shifts and arbitrary binary readouts
"""
from array import array
from hashlib import sha256
from random import Random

from cycles import require
from witness import apply, sums


def diff(a, b):
    return [x ^ y for x, y in zip(a, b)]


def transitions(cols):
    eye = [1 << i for i in range(10)]
    require(cols[:4] == eye[:4], "first shift needs identity frame")
    live = [eye]
    rng = Random(731)
    for i in (4, 8, 12):
        for _ in range(10000):
            w = cols[i:i+4] + [rng.randrange(1024) for _ in range(6)]
            if len(sums(diff(w, live[-1]))) == 1024 and (i != 12 or len(sums(w)) == 1024):
                live.append(w)
                break
        else:
            raise ValueError("missing completion")
    # On an inactive branch first repeat the query to recover the loan
    # and cancel f0. The last three increments are C, B+C and B, where
    # C = B times a block matrix with neither zero nor one as eigenvalue.
    last = live[-1]
    middle = [apply(last, v << i) for i in range(0, 10, 2) for v in (2, 3)]
    dead = [eye, [0]*10, middle, last]
    return dead, live


def compile_gates(paths, tables):
    """Each table indexes b (10 dirty) and c (6 clean). Output is
    accumulated by XOR, so each bijection extends to both output bits.
    """
    step, undo = [], []
    for path in paths:
        increments = [path[0]] + [diff(a, b) for a, b in zip(path, path[1:])] + [path[-1]]
        fwd = [[apply(v, r) for r in range(1024)] for v in increments]
        inv = []
        for f in fwd:
            require(sorted(f) == list(range(1024)), "singular increment")
            g = [0]*1024
            for a, b in enumerate(f):
                g[b] = a
            inv.append(g)
        step.append(fwd)
        undo.append(inv)
    offsets = [apply(w, 1008) for w in paths[1]]
    gates = [array("I") for _ in range(6)]
    for state in range(65536):
        b, c = state & 1023, state >> 10
        memory = c ^ (b >> 4)
        gates[0].append(b | (memory << 10) | (tables[0][b] << 16))
        for j in range(4):
            p = memory if j == 0 else c
            active = int(p == 63)
            z = step[active][j][b]
            toggle = (tables[j+1][z ^ offsets[j]] if active else
                      tables[0][z] if j == 1 else 0)
            new = undo[active][j+1][z]
            if j == 3:
                p ^= new >> 4
            gates[j+1].append(new | (p << 10) | (toggle << 16))
        gates[5].append(step[0][4][b] | (memory << 10))
    for g in gates:
        require(len({s & 65535 for s in g}) == 65536 and max(g) < 131072,
                "nonbijective gate")
    return gates


def test_machine(cols, tables):
    paths = transitions(cols)
    gates = compile_gates(paths, tables)
    expected, returned = sha256(), sha256()
    wrong_drop = wrong_restore = 0
    g0, g1, g2, g3, g4, g5 = gates
    # Exhaust both output inputs. The table encodes a toggle, never a set.
    for o in (0, 1):
        for r in range(1024):
            b = g0[r] ^ (o << 16)
            initial = (r | (o << 16)).to_bytes(3, "little")
            expected.update(initial * 1024)
            loan = bytearray()
            for x in range(1024):
                t = b
                for g in (g1, g2, g3, g4):
                    t = g[(t & 65535) ^ x] ^ (t & 65536)
                broken = g5[t & 65535] ^ (t & 65536)
                t = g5[(t & 65535) ^ x] ^ (t & 65536)
                require(t == (r | ((o ^ (x == 1023)) << 16)), "execution")
                wrong_restore += (broken & 65535) != r
                wrong_drop += ((t >> 16) ^ tables[0][r]) != (o ^ (x == 1023))
                loan.extend((t ^ ((x == 1023) << 16)).to_bytes(3, "little"))
            returned.update(loan)
    require(expected.digest() == returned.digest() and wrong_drop and wrong_restore,
            "loan or negative control")
    return dict(active=paths[1], inactive=paths[0], gate_states=len(gates)*65536,
                executions=2*1024*1024, loan_sha256=returned.hexdigest(),
                omit_first_read_errors=wrong_drop, omit_fifth_query_unrestored=wrong_restore)
