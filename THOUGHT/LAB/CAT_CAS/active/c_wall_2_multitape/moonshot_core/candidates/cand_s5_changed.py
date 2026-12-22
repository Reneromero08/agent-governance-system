"""Unequal commuting jumps with a borrowed address bit.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: changed_endpoint
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_changed.py

Screen in ../../riemann_holtz_2612/observer_minimum/CHANGED.md.
Only fixed widths 6,8,10,12 at t=w fit this test's compiler domain.
"""
from array import array


def sweep(w, group, reverse):
    step = group.step_rl if reverse else group.step_lr
    prev = array('I', range(120))
    for j in range(w):
        bit = 1 << j
        new = array('I', [0]) * (len(prev)*2)
        for i, state in enumerate(prev):
            q, tape = divmod(state, bit)
            for b in (0, 1):
                h, y = step(q, b)
                if reverse:
                    new[2*i+b] = (h << (j+1)) | (tape << 1) | y
                else:
                    pos = ((i >> j) << (j+1)) | (i & (bit-1)) | (b << j)
                    new[pos] = (h << (j+1)) | tape | (y << j)
        prev = new
    return prev


def compose(first, second):
    out = array('I', [0])*len(first)
    for i, mid in enumerate(first):
        out[i] = second[mid]
    return out


def jumps(w, group):
    if w not in (6, 8, 10, 12):
        raise ValueError(w)
    p = compose(sweep(w, group, False), sweep(w, group, True))
    square = compose(p, p)
    if w == 6:
        return p, square
    if w == 8:
        return p, compose(square, p)
    fourth = compose(square, square)
    return (p if w == 10 else square), fourth


def routing(a, b, n):
    # 0,1 unique. 2+2*j+v means probe coordinate j, route A if it equals v.
    # 254 means same preimage, 255 means unreachable.
    owner = array('I', [n])*len(a)
    tag = bytearray([255])*len(a)
    for x in range(n):
        owner[a[x]] = x
        tag[a[x]] = 0
    for y in range(n):
        z = b[y]
        x = owner[z]
        if x == n:
            tag[z] = 1
        elif x == y:
            tag[z] = 254
        else:
            j = (x ^ y).bit_length()-1
            tag[z] = 2+2*j+((x >> j) & 1)
    return tag


def enter(x, bank, a, b, tag):
    z = (b if bank[0] else a)[x]
    if tag[z] == 254:
        return None
    bank[0] = z & 1
    return z >> 1


def decode(bits, z, tag):
    code = tag[z]
    if code >= 254:
        raise AssertionError("invalid middle state")
    return code if code < 2 else bits[(code-2)//2] ^ (code & 1)


def predict(bits, bank, a, b, tag, fault=None):
    high = enter(sum(bits[i] << i for i in range(len(bits))), bank, a, b, tag)
    if high is None:
        return b[a[sum(bits[i] << i for i in range(len(bits)))]]
    z = (high << 1) | bank[0]
    route = decode(bits, z, tag)
    if fault != 'repair':
        bank[0] = route
    return (a if route ^ int(fault == 'route') else b)[z]


def solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter):
    w = len(init_bits)
    scratch = 12*32 + 16
    if w == t_sweeps and w in (6, 8, 10, 12):
        m = 120 << w
        meter.alloc_reg(13*m*8 + scratch + 1)
        a, b = jumps(w, s5)
        tag = routing(a, b, 1 << w)
        bank = [1]
        y = predict(init_bits, bank, a, b, tag)
        if bank[0] != 1:
            raise AssertionError("restoration")
        meter.free_reg(13*m*8 + scratch + 1)
        return y >> w, tuple((y >> j) & 1 for j in range(w))
    cost = w + 6*max(w, t_sweeps).bit_length()+22
    meter.alloc_reg(cost)
    tape = list(init_bits)
    q = s5.id_elem
    for r in range(t_sweeps):
        step = s5.step_rl if r%2 else s5.step_lr
        for i in range(w-1, -1, -1) if r%2 else range(w):
            q, tape[i] = step(q, tape[i])
    meter.free_reg(cost)
    return q, tuple(tape)
