"""Regenerate a return on a bidirectional walk. No tape row or seed list.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: reversible_regeneration
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_regen.py

Screen in ../../riemann_holtz_2612/observer_minimum/REGEN.md.
"""


def setup(group):
    gens = ((group.gL0, group.gL1), (group.gR0, group.gR1))
    inv = tuple(tuple(group.mul[g].index(0) for g in pair) for pair in gens)
    return group.mul, gens, inv, (group.nlL, group.nlR)


def move(tables, side, aligned, q, b, fault=None):
    mul, gens, inv, flips = tables
    if aligned:
        p = mul[q][gens[side][b]]
        return p, b ^ flips[side][p]
    g = gens[side][b] if fault == 'inverse' else inv[side][b]
    p = mul[q][g]
    return p, b ^ flips[side][p if fault == 'flip' else q]


def space(w, t):
    return 7*t + 6*max(w, t, 1).bit_length() + 8*7 + 12


def walk(x, t, group, answer, full, audit, fault):
    tables = setup(group)
    if audit:
        audit('setup', sum(map(sum,tables[2]))+4)
    heads = [0]*t
    passes = t + int(full and t%2 == 0)
    for r in range(passes):
        direction = r & 1
        if r < t:
            heads[r] = answer[0] if fault != 'zero' else 0
        length = min(r+1,t)
        for i in reversed(range(len(x))) if direction else range(len(x)):
            b = x[i]
            for j in range(length):
                aligned = (j & 1) == direction
                heads[j], b = move(tables, j & 1, aligned, heads[j], b, fault)
                if audit:
                    audit('cell', r, i, j, heads[j], b)
            if full and r == passes-1:
                yield b
        if r < t:
            answer[0] = heads[r]
        # At the far edge the first two heads agree. At the near edge
        # the first is identity, the next two agree, and so on.
        if direction and heads[0] != group.id_elem:
            raise ValueError("origin mismatch")
        for j in range(direction, length-1, 2):
            if heads[j] != heads[j+1]:
                raise ValueError("turn mismatch")
        if audit:
            audit('scan', r, answer[0])


def evaluate(x, t, group, meter, full=True, audit=None, fault=None):
    charge = space(len(x), t)
    meter.alloc_reg(charge)
    try:
        answer = [group.id_elem]
        # Write-only destination. A head-only call emits no symbols.
        out = tuple(walk(x,t,group,answer,full,audit,fault))
        return answer[0], out
    finally:
        meter.free_reg(charge)


def regenerate(x, pair, group, meter, audit=None):
    return evaluate(x,2*pair,group,meter,False,audit)[0]


def solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter):
    return evaluate(init_bits,t_sweeps,s5,meter)
