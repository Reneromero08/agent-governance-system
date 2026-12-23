"""Stream one evolved digit from nested sweeps over a shared cursor.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: streamed_projection
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_projection.py
"""


from math import isqrt


def setup(w):
    k = min(w, 2) if w <= 4 else (3 if w == 8 else min(w, 2*(w-1).bit_length()))
    n = (w+k-1)//k
    size = 1 << (n-1).bit_length()
    p = (1 << k)+1
    while any(p % i == 0 for i in range(2, isqrt(p)+1)):
        p += max(size, 2)
    g = 1
    if size > 1:
        for a in range(2, p):
            g = pow(a, (p-1)//size, p)
            if pow(g, size//2, p) != 1:
                break
    return k, p, n, size, g, pow(size, -1, p)


def charges(w, t, params):
    k, p = params[:2]
    b, f = max(w, t).bit_length(), p.bit_length()
    return k + 12*f + 10*b + 24, 14*f + 12*b + 24


def digit(x, r, j, s5, bank, params, meter, frame, mode='feedback'):
    k, p, n, size, g, scale = params
    w = len(x)
    if r == 0:
        value = 0
        for i in range(j*k, min(w, (j+1)*k)):
            value |= x[i] << (i % k)
        return s5.id_elem, value
    meter.push_frame(frame)
    rev = (r-1) & 1
    step = s5.step_rl if rev else s5.step_lr
    mask = (1 << k)-1
    total = left = right = offset = 0
    for a in range(size):
        z = pow(g, bank[0] % size, p)
        acc = 0
        for u in (range(n-1, -1, -1) if rev else range(n)):
            prev, value = digit(x, r-1, u, s5, bank, params, meter, frame, mode)
            if u == (n-1 if rev else 0):
                q = prev
            v = 0
            length = min(k, w-u*k)
            for i in (range(length-1, -1, -1) if rev else range(length)):
                q, bit = step(q, (value >> i) & 1)
                v |= bit << i
            acc = (acc + v*pow(z, u, p)) % p
        total = (total + acc*pow(z, (-j) % size, p)) % p
        if a+1 == size or mode == 'frozen':
            continue
        if mode != 'fixed' and acc & 1:
            left += 1
            new = -left
        else:
            right += 1
            new = right
        bank[0] = (bank[0]+new-offset) & mask
        offset = new
    if mode != 'no_undo':
        bank[0] = (bank[0]-offset) & mask
    meter.pop_frame()
    return q, total*scale % p


def full(x, t, s5, meter, bank, mode='feedback'):
    if t == 0:
        return s5.id_elem, tuple(x)
    w = len(x)
    params = setup(w)
    k, _, n = params[:3]
    base, frame = charges(w, t, params)
    meter.alloc_reg(base+w)
    tape = [0]*w
    for j in range(n-1, -1, -1):
        prev, v = digit(x, 1, j, s5, bank, params, meter, frame, mode)
        if j == n-1:
            q = prev
        for i in range(min(w, (j+1)*k)-1, j*k-1, -1):
            bit = (v >> (i % k)) & 1
            if t > 1:
                q, bit = s5.step_rl(q, bit)
            tape[i] = bit
    for r in range(2, t):
        step = s5.step_rl if r & 1 else s5.step_lr
        for i in (range(w-1, -1, -1) if r & 1 else range(w)):
            q, tape[i] = step(q, tape[i])
    meter.free_reg(base+w)
    return q, tuple(tape)


def solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter):
    return full(init_bits, t_sweeps, s5, meter, [0])
