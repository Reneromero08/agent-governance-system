"""Borrow a point, retain a residue, recover the source for the full grid.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: borrowed_evaluation_point
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_borrowed_point.py
"""
def params(w):
    k = min(w, max(1, 2*(w-1).bit_length()))
    if w == 8:
        k = 3  # small exhaustive control
    p = (1 << k) + 1
    trial = 3
    while trial*trial <= p:
        if p % trial == 0:
            p += 2
            trial = 3
        else:
            trial += 2
    return k, p


def fold(src, end, k, p, z, bank, copy=None, high=0):
    # Right-aligned base 2^k digits. Only the first can be short.
    digit = 0
    for i in range(end):
        bit = src[i]
        if copy is not None:
            copy[i] = bit
        digit = (digit << 1) | bit
        if (end-i-1) % k == 0:
            r = (((high << k) | bank[0])*z + digit) % p
            bank[0] = r & ((1 << k)-1)
            high = r >> k
            digit = r = 0
    return (high << k) | bank[0]


def borrow(src, k, p, bank):
    z, bank[0] = bank[0], 0
    high = fold(src, len(src), k, p, z, bank) >> k
    return z, high


def compare(x, y, bank, omit=False):
    w = len(x)
    k, p = params(w)
    z, high = borrow(x, k, p, bank)
    # Cut. Only (z,high,bank) carry information from x.
    hx = (high << k) | bank[0]
    bank[0] = 0
    hy = fold(y, w, k, p, z, bank)
    bank[0] = z
    if hx != hy or omit:
        return hx == hy
    # Equality of the residues implies equality of the final digits
    # once all previous digits agree. Fixed-length scan for accounting.
    same = True
    for i in range(w-k):
        same &= x[i] == y[i]
    return same


def full(x, t, s5, meter, bank):
    w = len(x)
    k, p = params(w)
    b = max(w, t).bit_length()
    # w work bits, k dirty, field arithmetic, counters and finite control
    cost = w + k + 10*(k+1) + 6*b + 16
    meter.alloc_reg(cost)
    z, high = borrow(x, k, p, bank)
    residue = (high << k) | bank[0]
    bank[0] = 0
    tape = [0]*w
    prefix = fold(x, w-k, k, p, z, bank, tape)
    last = (residue - prefix*z) % p
    bank[0] = z
    for j in range(k):
        tape[w-1-j] = (last >> j) & 1
    q = s5.id_elem
    for sweep in range(t):
        rev = sweep & 1
        step = s5.step_rl if rev else s5.step_lr
        for i in range(w-1, -1, -1) if rev else range(w):
            q, tape[i] = step(q, tape[i])
    meter.free_reg(cost)
    return q, tuple(tape)


def solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter):
    return full(init_bits, t_sweeps, s5, meter, [0])
