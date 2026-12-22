"""Certify a translated prefix using two sets, never a trajectory.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: relative_sweep_return
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_sweep.py

See ../../riemann_holtz_2612/observer_minimum/SWEEP.md for the screen.
"""
from __future__ import annotations


def agree(s5, h, seen, audit):
    for pred, mask in ((s5.nlL, seen[0]), (s5.nlR, seen[1])):
        for q in range(120):
            if audit:
                audit("set_tests", 1)
            if mask >> q & 1:
                if audit:
                    audit("comparisons", 1)
                if pred[q] != pred[s5.mul[h][q]]:
                    return False
    return True


def copies(group, g, seen, limit, audit, fault):
    # At the start of copy i the head is g**i, counting from zero.
    if g == group.id_elem:
        return limit, g
    h = g
    for i in range(1, limit+1):
        if fault != "blind" and not agree(group, h, seen, audit):
            return i-1, h
        h = group.mul[h][g]
        if audit:
            audit("powers", 1)
        if h == group.id_elem:
            # All distinct translates checked. Order is i+1.
            for _ in range((limit-i) % (i+1)):
                h = group.mul[h][g]
                if audit:
                    audit("powers", 1)
            return limit, h
    return limit, h


def space(w, t, mode):
    common = w + 8*max(w, t, 1).bit_length()+4*7+12
    return common if mode == "cycle" else common+240+2


def evaluate(x, t, group, bank, meter, mode="adaptive", audit=None, fault=None):
    w = len(x)
    adaptive = mode == "adaptive"
    charge = space(w, t, mode)+int(adaptive)
    meter.alloc_reg(charge)
    saved = bank[0] if adaptive else 0
    parity = 0
    seen = [0, 0] if mode != "cycle" else None
    tape = list(x)
    q = group.id_elem
    r = 0
    searching = True
    while r < t:
        side = r%2
        step = group.step_rl if side else group.step_lr
        for i in reversed(range(w)) if side else range(w):
            old = tape[i]
            q, tape[i] = step(q, old)
            if seen is not None:
                if searching:
                    seen[side] |= 1 << q
                if adaptive:
                    bank[0] ^= old ^ tape[i]
                else:
                    parity ^= old ^ tape[i]
        if audit:
            audit("sweeps", 1)
            if seen is not None and searching:
                audit("set_writes", w)
        r += 1
        if not searching or r%2 or 2*r > t:
            continue
        if mode == "cycle":
            if q != group.id_elem:
                continue
        elif (bank[0] != saved if adaptive else parity):
            continue
        if audit:
            audit("filter_pass", 1)
        if fault != "parity":
            for i in reversed(range(w)) if saved else range(w):
                if audit:
                    audit("source_checks", 1)
                if tape[i] != x[i]:
                    break
            else:
                i = -1
            if i != -1:
                continue
        if audit:
            audit("returns", 1)
        times, h = copies(group, q, seen, (t-r)//r, audit, fault)
        if times:
            if audit:
                audit("drift" if q != group.id_elem else "exact", 1)
                audit("skipped", r*times)
                audit("prefix", r)
            r += r*times
            q = h
            searching = False
    if adaptive and fault != "repair":
        # The skipped blocks return the tape, so their net parity is zero.
        for i in range(w):
            bank[0] ^= tape[i] ^ x[i]
        if audit:
            audit("repair_reads", w)
    result = q, tuple(tape)
    meter.free_reg(charge)
    return result


def solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter):
    bank = [1]
    result = evaluate(init_bits, t_sweeps, s5, bank, meter)
    if bank != [1]:
        raise AssertionError("restoration failed")
    return result
