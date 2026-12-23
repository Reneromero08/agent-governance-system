"""Input-steered cyclic coverage with in-place interpolation of the stream.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: endogenous_point_coverage
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_dispersion.py
"""


def setup(w):
    k = 3 if w == 8 else min(w, max(1, 2*(w-1).bit_length()))
    p = (1 << k)+1
    j = 3
    while j*j <= p:
        if p % j == 0:
            p += 2
            j = 3
        else:
            j += 2
    return k, p, (w+k-1)//k


def residue(x, z, k, p):
    v = digit = 0
    w = len(x)
    for i in range(w):
        digit = 2*digit+x[i]
        if (w-1-i) % k == 0:
            v = (v*z+digit) % p
            digit = 0
    return v


def walk(x, bank, k, p, n, y=None, samples=None, mode='feedback',
         trace=None, undo=True):
    mask = (1 << k)-1
    left = right = offset = 0
    for j in range(n):
        a = residue(x, bank[0], k, p)
        if trace is not None:
            trace.append(bank[0])  # verification only
        if samples is not None:
            samples[offset % n] = a
        ok = y is None or a == residue(y, bank[0], k, p)
        if not ok or j+1 == n:
            break
        if mode == 'frozen':
            continue
        if mode == 'feedback' and a & 1:
            left += 1
            step = -left
        else:
            right += 1
            step = right
        bank[0] = (bank[0]+step-offset) & mask
        offset = step
    if undo:
        bank[0] = (bank[0]-offset) & mask
    return ok, j+1, left


def recover(x, bank, k, p, n, mode='feedback'):
    a = [0]*n
    _, _, left = walk(x, bank, k, p, n, samples=a, mode=mode)
    # Samples lie consecutively in the point ring, not necessarily in
    # visit order. Slots are signed displacements modulo n.
    mask = (1 << k)-1
    base = bank[0]-left
    for gap in range(1, n):
        for j in range(n-1, gap-1, -1):
            u = (j-left) % n
            den = ((base+j) & mask) - ((base+j-gap) & mask)
            a[u] = ((a[u]-a[(u-1) % n])*pow(den, -1, p)) % p
    # Expand Newton form from the top degree, overwriting each level.
    for i in range(n-2, -1, -1):
        z = (base+i) & mask
        for j in range(i, n-1):
            u = (j-left) % n
            a[u] = (a[u]-z*a[(u+1) % n]) % p
    return a, left


def full(x, t, s5, meter, bank, mode='feedback'):
    w = len(x)
    k, p, n = setup(w)
    # One array, dirty cursor and conservative arithmetic/control scratch.
    scratch = k + 14*(k+1) + 8*max(w,t).bit_length() + 16
    charge = scratch + n*(k+1)
    meter.alloc_reg(charge)
    a, left = recover(x, bank, k, p, n, mode)
    q = s5.id_elem
    for r in range(t):
        step = s5.step_rl if r & 1 else s5.step_lr
        for i in (range(w-1, -1, -1) if r & 1 else range(w)):
            j, b = divmod(w-1-i, k)
            slot = (j-left) % n
            bit = (a[slot] >> b) & 1
            q, new = step(q, bit)
            a[slot] ^= (bit ^ new) << b
    out = tuple((a[(i//k-left) % n] >> (i % k)) & 1 for i in range(w-1,-1,-1))
    meter.free_reg(charge)
    return q, out


def solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter):
    return full(init_bits, t_sweeps, s5, meter, [0])
