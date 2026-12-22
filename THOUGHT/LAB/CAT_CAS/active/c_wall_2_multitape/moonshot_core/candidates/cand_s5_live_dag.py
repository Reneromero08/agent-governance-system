"""Topological S5 sweep with adaptive clean/borrowed word roles.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: adaptive_live_dag
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_live_dag.py

Screen in ../../riemann_holtz_2612/observer_minimum/DAG.md.
Logical packed widths, not Python heap. Charge both rails to the meter.
The fixture provides a dirty bank, never a second copy of its initial value.
"""


def put(value, seed):
    if value.bit_count() & 1:
        return seed, seed ^ value
    return seed ^ value, seed


def original(a, d, value):
    return a if value.bit_count() & 1 else d


def budget(w, t):
    # w,t,r,c,word index and loop endpoint, q and q', flags and offsets.
    # Extra packed workspace: 6 triples (a,d,value,seed,mask,new value).
    return 6 * max(w, t).bit_length() + 14 + 8 + 18


def evaluate(bits, t, s5, dirty, audit=None, fault=None):
    w = len(bits)
    clean = []
    for i in range(0, w, 3):
        v = 0
        for j in range(min(3, w-i)):
            v |= bits[i+j] << j
        h = i // 3
        clean.append(0)
        clean[h], dirty[h] = put(v, dirty[h])
    q = s5.id_elem
    for r in range(t):
        step = s5.step_rl if r & 1 else s5.step_lr
        for i in (range(w-1, -1, -1) if r & 1 else range(w)):
            h, j = divmod(i, 3)
            a, d = clean[h], dirty[h]
            v = a ^ d
            seed = d if fault == 'fixed' else original(a, d, v)
            q, out = step(q, (v >> j) & 1)
            u = (v & ~(1 << j)) | (out << j)
            clean[h], dirty[h] = put(u, seed)
            if audit is not None:
                audit(r, i, q, out, v, u, d, dirty[h])
    for h in range(len(dirty)):
        a, d = clean[h], dirty[h]
        v = a ^ d
        if fault != 'omit':
            dirty[h] = original(a, d, v)
        clean[h] = v
    return q, tuple((clean[i//3] >> (i%3)) & 1 for i in range(w))


def solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter):
    w = len(init_bits)
    charge = 2*w + budget(w, t_sweeps)
    meter.alloc_reg(charge)
    # Harness has no seed argument. External tests inject all small seeds.
    dirty = [5 & ((1 << min(3, w-i))-1) for i in range(0, w, 3)]
    result = evaluate(init_bits, t_sweeps, s5, dirty)
    for i in range(0, w, 3):
        if dirty[i//3] != 5 & ((1 << min(3, w-i))-1):
            raise AssertionError("restoration")
    meter.free_reg(charge)
    return result
