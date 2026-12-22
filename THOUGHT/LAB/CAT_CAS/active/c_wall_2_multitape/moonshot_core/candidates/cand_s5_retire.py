"""Irrevocable bit output and a data-dependent final pair of probes.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: adaptive_output_retirement
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_retire.py

Screen in ../../riemann_holtz_2612/observer_minimum/RETIRE.md.
"""


def pending(code, axis, value):
    pos = value << axis
    return ((code >> pos) & 1) | (((code >> (pos+(2 >> axis))) & 1) << 1)


def score(table, axis):
    zero = one = 0
    for code in table:
        zero += pending(code, axis, 0) in (1, 2)
        one += pending(code, axis, 1) in (1, 2)
    return max(zero, one)


def build(x, t, group, table):
    w = len(x)
    prefix = [x[i] for i in range(w-2)]
    tape = [0]*w
    for j in range(4):
        for i in range(w-2):
            tape[i] = prefix[i]
        tape[-2] = j & 1
        tape[-1] = j >> 1
        q = group.id_elem
        for r in range(t):
            step = group.step_rl if r & 1 else group.step_lr
            for i in (range(w-1, -1, -1) if r & 1 else range(w)):
                q, tape[i] = step(q, tape[i])
        for i in range(w):
            table[i] |= tape[i] << j
        for i in range(7):
            table[w+i] |= ((q >> i) & 1) << j


def retire(x, t, group, meter, write, bank=None, fixed=False, fault=None):
    w = len(x)
    if w < 2:
        raise ValueError("two probes required")
    n = w+7
    k = max(n, t).bit_length()
    common = 8*k+48+int(bank is not None)
    meter.alloc_reg(common+4*n+2*w-2)
    table = [0]*n
    build(x, t, group, table)
    meter.free_reg(2*w-2)
    for i in range(n):
        if table[i] in (0, 15):
            write(i, table[i] & 1)
            table[i] = 0
    axis = 0 if fixed else int(score(table, 1) < score(table, 0))
    first = x[w-2+axis]
    for i in range(n):
        code = table[i]
        if code:
            code = pending(code, axis, first)
            if code in (0, 3):
                write(i, code & 1)
                code = 0
            elif bank is not None and fault != 'orientation':
                # Swapping the two alternatives complements a live pair.
                code ^= 3*bank[0]
            table[i] = code
    first = code = 0
    # Entries now have only two bits each, compactable in place.
    meter.free_reg(2*n)
    last = x[w-1-axis]
    if bank is not None:
        bank[0] ^= last
    for i in range(n):
        if table[i]:
            j = last if bank is None else bank[0]
            write(i, (table[i] >> j) & 1)
            table[i] = 0
    if bank is not None and fault != 'repair':
        bank[0] ^= last
    meter.free_reg(common+2*n)


def solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter):
    w = len(init_bits)
    # Harness output adapter. The solver only receives the write operation.
    out = [None]*(w+7)
    retire(init_bits, t_sweeps, s5, meter, out.__setitem__, [1])
    return sum(out[w+i] << i for i in range(7)), tuple(out[:w])
