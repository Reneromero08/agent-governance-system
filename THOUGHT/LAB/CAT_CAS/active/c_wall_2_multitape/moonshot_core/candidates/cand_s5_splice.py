"""Folded pairs sharing one encoded signal across a balanced call tree.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: shared_observable_splice
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_splice.py

Screen in ../../riemann_holtz_2612/observer_minimum/SPLICE.md.
"""


def evaluate(x, t, group, meter, bank=None, check=None, fault=None):
    m = t//2
    size = max(len(x), t, 1).bit_length()
    dirty = bank is not None
    # Same driver allowance for both. Clean mode uses its anchor slot as wire.
    charge = 21*m + 6*size + 68 + int(dirty)
    frame = 3*size + 4
    meter.alloc_reg(charge)
    mul = group.mul
    right = group.gR0, group.gR1
    inv = (mul[right[0]].index(0), mul[right[1]].index(0))
    forward = group.step_lr
    flips = group.nlR
    seeds, left, back = [0]*m, [0]*m, [0]*m
    wire = bank if dirty else [0]

    def relay(lo, hi):
        if hi == lo+1:
            # Consume the logical wire, update both heads, replace the wire.
            left[lo], v = forward(left[lo], anchor ^ wire[0])
            wire[0] = anchor ^ v
            q = back[lo]
            back[lo] = mul[q][inv[v]]
            wire[0] ^= flips[q]
            return
        meter.push_frame(frame)
        try:
            split = (lo+hi)//2
            relay(lo, split)
            if fault == 'link' and lo == 0 and hi == n:
                wire[0] ^= 1
            relay(split, hi)
        finally:
            meter.pop_frame()

    def run():
        nonlocal n, anchor, p
        for n in range(m+1):
            for k in range(n):
                left[k] = seeds[k-1] if k else group.id_elem
                back[k] = seeds[k]
            p = seeds[n-1] if n else group.id_elem
            product = group.id_elem
            for bit in x:
                if n:
                    if dirty:
                        anchor = wire[0] ^ bit
                    else:
                        wire[0] = bit
                    relay(0, n)
                    out = wire[0] ^ anchor
                    if dirty and fault != 'repair':
                        wire[0] ^= bit ^ out
                    if check is not None:
                        check(wire[0])
                    bit = out
                if n < m:
                    p, v = forward(p, bit)
                    product = mul[right[v]][product]
                else:
                    if t & 1:
                        p, bit = forward(p, bit)
                    yield bit
            for k in range(n):
                if left[k] != back[k]:
                    raise ValueError("turn")
            if n < m:
                seeds[n] = mul[p][product]

    n = anchor = p = 0
    try:
        output = tuple(run())  # write-only destination
        return p, output
    finally:
        meter.free_reg(charge)


def solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter):
    return evaluate(init_bits, t_sweeps, s5, meter, [1])
