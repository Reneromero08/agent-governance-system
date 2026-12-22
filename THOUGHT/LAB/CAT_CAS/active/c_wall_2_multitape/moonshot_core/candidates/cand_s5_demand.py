"""Compute only requested S5 block jumps and reconstruct a short-route witness.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: demand_jumps
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_demand.py

Screen in ../../riemann_holtz_2612/observer_minimum/DEMAND.md.
No cross-call cache. Charge even unused slots.
"""
from array import array


def size(w):
    return max(2, ((w-1).bit_length()+1)//2)


def jump(group, q, v, k, side):
    step = group.step_rl if side else group.step_lr
    out = 0
    for j in range(k-1, -1, -1) if side else range(k):
        q, bit = step(q, (v >> j) & 1)
        out |= bit << j
    return q, out


def advance(group, q, tape, w, k, rounds, table, audit, fault):
    for r in range(rounds):
        side = r & 1
        for i in reversed(range(len(tape))) if side else range(len(tape)):
            v = tape[i]
            length = min(k, w-k*i)
            if length < k:
                q, tape[i] = jump(group, q, v, length, side)
                if audit:
                    audit('tail', length)
                continue
            key = ((120*side+q) << k) | v
            entry = table[key]
            if entry == 0:
                q, tape[i] = jump(group, q, v, k, side)
                table[key] = ((q << k) | tape[i])+1
                if audit:
                    audit('miss', key, q, tape[i])
            else:
                q, tape[i] = divmod(entry-1, 1 << k)
                if fault == 'hit':
                    tape[i] ^= 1
                if audit:
                    audit('hit', key, q, tape[i])
    return q


def short(x, group, q, tape, k, low, audit):
    left = group.id_elem
    inv = (group.index[(2, 0, 1, 3, 4)], group.index[(0, 4, 1, 2, 3)])
    for i in range(len(x)):
        bit = low if i == 0 else (tape[i//k] >> (i%k)) & 1
        left, mid = group.step_lr(left, x[i])
        if mid ^ group.nlR[q] != bit:
            if audit:
                audit('fold', i+1, False, False)
            return False
        q = group.mul[q][inv[mid]]
    if audit:
        audit('fold', len(x), True, q == left)
    return q == left


def enter(x, group, tape, t, k, bank, table, audit, fault):
    first = t-2 if bank[0] else 2
    q = advance(group, group.id_elem, tape, len(x), k, first, table, audit, fault)
    if bank[0] and short(x, group, q, tape, k, tape[0] & 1, audit):
        return q, True
    bank[0] = tape[0] & 1
    tape[0] &= ~1
    return q, False


def evaluate(x, t, group, bank, meter, audit=None, fault=None):
    w = len(x)
    k = size(w)
    slots = 240 << k
    code = 'H' if k <= 9 else 'I' if k <= 25 else 'Q'
    table = array(code, [0])*slots
    adaptive = bank is not None and t >= 6 and t%2 == 0
    registers = 16*max(w, t, slots).bit_length()+6*7+24
    cost = w+registers+8*table.itemsize*slots+int(bank is not None)
    meter.alloc_reg(cost)
    tape = [0]*((w+k-1)//k)
    for i in range(w):
        tape[i//k] |= x[i] << (i%k)
    q, last = group.id_elem, t
    if adaptive:
        q, escape = enter(x, group, tape, t, k, bank, table, audit, fault)
        if escape:
            last = 2
            if audit:
                audit('escape')
        else:
            route = int(not short(x, group, q, tape, k, bank[0], audit))
            tape[0] |= bank[0]
            if fault != 'repair':
                bank[0] = route
            last = 2 if route ^ int(fault == 'route') else t-2
    q = advance(group, q, tape, w, k, last, table, audit, fault)
    out = tuple((tape[i//k] >> (i%k)) & 1 for i in range(w))
    meter.free_reg(cost)
    return q, out


def solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter):
    bank = [1]
    answer = evaluate(init_bits, t_sweeps, s5, bank, meter)
    if bank != [1]:
        raise AssertionError("dirty bit changed")
    return answer
