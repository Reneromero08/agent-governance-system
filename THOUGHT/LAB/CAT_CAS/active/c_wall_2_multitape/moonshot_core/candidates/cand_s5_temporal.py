"""Fuse two neighboring S5 updates via a mixed Boolean derivative.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python3 -B core_wall2_harness.py candidates/cand_s5_temporal.py
MOONSHOT_BRANCH: temporal_reuse
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
Research-Gate: diagnostic transfer with remaining row explicitly charged
CONSTRUCTION INPUTS: immutable symbols, original S5 steps and an arbitrary bit
VERIFICATION INPUTS: full core answer, original bit
"""


def sample(step, q, x, y):
    q, a = step(q, x)
    q, b = step(q, y)
    return (q << 2) | (a << 1) | b


def reserve(w, t, dirty):
    # Six addressing/counter fields, PC, head and a local transition scratch.
    # Extra live words for paired evaluation: c, two singles, delta and answer.
    return w + 6*max(w, t).bit_length() + 8 + 7 + 16 + (45 + 1 if dirty else 0)


def evaluate(x, t, s5, meter, bank=None, fault=False):
    w = len(x)
    cost = reserve(w, t, bank is not None)
    meter.alloc_reg(cost)
    q = s5.id_elem
    row = [0]*w
    for r in range(t):
        src = x if r == 0 else row
        step = s5.step_rl if r & 1 else s5.step_lr
        inc = -1 if r & 1 else 1
        i = w-1 if r & 1 else 0
        if bank is not None:
            for _ in range(w//2):
                j = i+inc
                c = sample(step, q, 0, 0)
                a = sample(step, q, 1, 0)
                b = sample(step, q, 0, 1)
                delta = c ^ a ^ b ^ sample(step, q, 1, 1)
                value = c
                if src[i]:
                    value ^= c ^ a
                if src[j]:
                    value ^= c ^ b
                # Read y on both sides of the displacement. Do not keep x,y.
                if src[j] & bank[0]:
                    value ^= delta
                bank[0] ^= src[i]
                if (src[j] & bank[0]) and not fault:
                    value ^= delta
                bank[0] ^= src[i]
                q = value >> 2
                if fault and q >= 120:
                    meter.free_reg(cost)
                    return None
                row[i] = (value >> 1) & 1
                row[j] = value & 1
                i += 2*inc
        while 0 <= i < w:
            q, row[i] = step(q, src[i])
            i += inc
    meter.free_reg(cost)
    return q, tuple(row) if t else tuple(x)


def solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter):
    return evaluate(init_bits, t_sweeps, s5, meter, [0])
