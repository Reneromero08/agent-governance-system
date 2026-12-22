"""Fold the return path, then power constant runs if the test fails.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: folded_endpoint
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_endpoint.py

Screen in ../../riemann_holtz_2612/observer_minimum/ENDPOINT.md.
Orders of L0,L1,R0,R1 are 5,2,3,4. No per-word answer table.
"""


def fixed(x, group):
    a = b = group.id_elem
    inv0 = group.index[(2, 0, 1, 3, 4)]
    inv1 = group.index[(0, 4, 1, 2, 3)]
    for i in range(len(x)):
        bit = x[i]
        a = group.mul[a][group.gL1 if bit else group.gL0]
        delta = group.nlL[a]
        if delta != group.nlR[b]:
            return False
        b = group.mul[b][inv1 if bit ^ delta else inv0]
    return a == b


def power(tape, start, stride, n, bit, q, group, bank, fault=None):
    if stride == 1:
        g, p = (group.gL1, 2) if bit else (group.gL0, 5)
        pred = group.nlL
    else:
        g, p = (group.gR1, 4) if bit else (group.gR0, 3)
        pred = group.nlR
    if fault == 'period':
        p -= 1
    base = end = q
    residue = n % p
    for j in range(min(p, n)):
        q = base if j+1 == p else group.mul[q][g]
        if j+1 == residue:
            end = q
        first = start + stride*j
        if bank is None or j+p >= n:
            flip = pred[q]
            for k in range(j, n, p):
                tape[start+stride*k] = bit ^ flip
        else:
            for k in range(j, n, p):
                tape[start+stride*k] ^= bank[0]
            bank[0] ^= pred[q]
            for k in range(j, n, p):
                tape[start+stride*k] ^= bank[0]
            if fault != 'repair':
                bank[0] ^= tape[first] ^ bit
    return end


def overhead(w, t):
    # Counters, head registers and scalar control. Excludes bank.
    return 9 * max(w+1, t+1).bit_length() + 5*7 + 16


def evaluate(x, t, group, bank, meter, screen=True, audit=None):
    w = len(x)
    cost = overhead(w, t) + int(bank is not None)
    meter.alloc_reg(cost)
    if screen and t >= 4 and t%2 == 0 and fixed(x, group):
        result = group.id_elem, tuple(x[i] for i in range(w))
    else:
        meter.alloc_reg(w)
        tape = [x[i] for i in range(w)]
        q = group.id_elem
        for r in range(t):
            stride = -1 if r%2 else 1
            i = w-1 if r%2 else 0
            left = w
            while left:
                bit = tape[i]
                n = 1
                while n < left and tape[i+stride*n] == bit:
                    n += 1
                q = power(tape, i, stride, n, bit, q, group, bank)
                if audit:
                    audit(r, i, n, bit, q, tape)
                left -= n
                i += stride*n
        result = q, tuple(tape)
        meter.free_reg(w)
    meter.free_reg(cost)
    return result


def solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter):
    bank = [1]
    result = evaluate(init_bits, t_sweeps, s5, bank, meter)
    if bank != [1]:
        raise AssertionError("borrowed bit changed")
    return result
