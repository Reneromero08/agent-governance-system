"""A source-relative frontier for balanced S5 ping-pong.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: selective_source_frontier
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_reread.py

Screen in ../../riemann_holtz_2612/observer_minimum/REREAD.md.
The two packed stacks share a bit budget. Audit callbacks are external.
"""


def overhead(w, t):
    # Eight counters, two heads, four bytes of payload, 16 flags/local bits.
    return 8 * max(w+(w+7)//8, t+1).bit_length() + 14 + 32 + 16


def evaluate(x, t, group, bank, meter=None, audit=None, fault=None):
    w = len(x)
    n = (w+7)//8
    cost = overhead(w, t) + (n if bank is not None else 0)
    if meter:
        meter.alloc_reg(cost)
    q = group.id_elem
    old = []
    # r=t only decodes into the output sink. No earlier output.
    for r in range(t+1):
        new = []
        if r == t:
            output = [0]*w
        step = group.step_rl if r & 1 else group.step_lr
        for i in (range(n-1, -1, -1) if r & 1 else range(n)):
            start = 8*i
            size = min(8, w-start)
            packed = None
            if r:
                packed, v = old.pop()
                if meter:
                    meter.free_reg(2 if packed else size+1)
            # Reuse every loaded input block for the next comparison.
            if r == 0 or packed:
                source = 0
                for j in range(size):
                    source |= x[start+j] << j
                if r == 0:
                    v = source
                else:
                    if bank is not None:
                        if fault != 'sign':
                            v ^= bank[i]
                        if fault != 'repair':
                            bank[i] ^= source & 1
                    v = source ^ (((1 << size)-1) if v else 0)
            if r == t:
                for j in range(size):
                    output[start+j] = (v >> j) & 1
                if audit:
                    audit(r, i, packed, None, 0, 0, q)
                continue
            for j in (range(size-1, -1, -1) if r & 1 else range(size)):
                q, out = step(q, (v >> j) & 1)
                v = (v & ~(1 << j)) | (out << j)
            tests = 0
            if packed is False:
                source = 0
                for j in range(size):
                    source |= x[start+j] << j
                    tests += 1
                    if ((source ^ v) >> j) & 1 != (source ^ v) & 1:
                        break
            delta = source ^ v
            compact = delta == 0 or delta == (1 << size)-1
            if audit:
                audit(r, i, packed, compact, tests, v, q)
            if compact:
                if bank is None:
                    v = delta & 1
                else:
                    v = (v & 1) ^ bank[i]
                    bank[i] ^= source & 1
            new.append((compact, v))
            if meter:
                meter.alloc_reg(2 if compact else size+1)
        if old:
            raise AssertionError("unconsumed frontier")
        old = new
    if meter:
        meter.free_reg(cost)
    return q, tuple(output)


def solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter):
    n = (len(init_bits)+7)//8
    dirty = [i & 1 for i in range(n)]
    result = evaluate(init_bits, t_sweeps, s5, dirty, meter)
    if any(d != i & 1 for i, d in enumerate(dirty)):
        raise AssertionError("dirty mismatch")
    return result
