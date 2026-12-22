"""One more joint observable per read-only pass, no row or recursion.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: shared_return_heads
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_bundle.py

Screen in ../../riemann_holtz_2612/observer_minimum/BUNDLE.md.
"""


def space(w, t):
    # Three arrays, indices, group scratch (including inverses), bits and control.
    return 21*(t//2) + 6*max(w, t, 1).bit_length() + 8*7 + 12


def stream(x, t, group, last, initial, audit, fault):
    m = t//2
    mul = group.mul
    right = (group.gR0, group.gR1)
    inv = (mul[right[0]].index(0), mul[right[1]].index(0))
    if audit:
        audit('setup', sum(inv)+2)
    left = [0]*m
    back = [0]*m
    seeds = [0]*m
    forward = group.step_lr
    flips = group.nlR
    for n in range(m+1):
        if fault == 'seed' and n == m and m:
            seeds[m-1] = (seeds[m-1]+1) % 120
        for k in range(n):
            left[k] = seeds[k-1] if k else initial
            back[k] = seeds[k]
        p = seeds[n-1] if n else initial
        product = group.id_elem
        for bit in x:
            # One live column. Reuse all known pairs for the entire row.
            for k in range(n):
                left[k], mid = forward(left[k], bit)
                q = back[k]
                back[k] = mul[q][inv[mid]]
                bit = mid ^ flips[back[k] if fault == 'flip' else q]
            if n < m:
                p, mid = forward(p, bit)
                if fault == 'order':
                    product = mul[product][right[mid]]
                else:
                    product = mul[right[mid]][product]
            else:
                if t & 1:
                    p, bit = forward(p, bit)
                yield bit
        for k in range(n):
            if left[k] != back[k]:
                raise ValueError("inconsistent turn")
        if n < m:
            seeds[n] = mul[p][product]
            if audit:
                audit('seed', seeds[n])
        if audit:
            audit('scan', n)
    last[0] = p


def evaluate(x, t, group, meter, initial=0, audit=None, fault=None):
    charge = space(len(x), t)
    meter.alloc_reg(charge)
    try:
        last = [0]
        # The tuple is solely the harness's write-only destination.
        out = tuple(stream(x, t, group, last, initial, audit, fault))
        return last[0], out
    finally:
        meter.free_reg(charge)


def solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter):
    return evaluate(init_bits, t_sweeps, s5, meter)
