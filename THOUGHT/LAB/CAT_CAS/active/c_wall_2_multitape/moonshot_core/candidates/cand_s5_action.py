"""Visit the same 240 arbitrary bits at every cell, then undo by inversion.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: shared_reversible_action
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_action.py

Screen in ../../riemann_holtz_2612/observer_minimum/ACTION.md.
"""


def compile_law(group):
    masks = []
    inverse = []
    for step in (group.step_lr, group.step_rl):
        columns = [0]*8
        undo = [0]*240
        for i in range(240):
            h, y = step(i >> 1, i & 1)
            dest = 2*h+y
            undo[dest] = i
            for j in range(8):
                if (dest >> j) & 1:
                    columns[j] |= 1 << i
        masks.append(columns)
        inverse.append(undo)
    return masks, inverse


def observe(bits, masks):
    value = 0
    for j in range(8):
        value |= ((bits & masks[j]).bit_count() & 1) << j
    return value


def space(w, t):
    # Cold packed reservation including masks, inverse and wide temporaries.
    return w + 6*max(w,t,1).bit_length() + 96 + 3*240 + 2*240*16


def evaluate(x, t, group, meter, bank, fault=None):
    w = len(x)
    charge = space(w,t)
    meter.alloc_reg(charge)
    try:
        masks, undo = compile_law(group)
        tape = list(x)
        q = 0
        for r in range(t):
            side = r & 1
            for j in (range(w-1,-1,-1) if side else range(w)):
                label = 2*q+tape[j]
                before = observe(bank[0], masks[side])
                bank[0] ^= 1 << label
                dest = before ^ observe(bank[0], masks[side])
                if fault == 'read' and r == 0 and j == 0:
                    dest ^= 1
                q, tape[j] = dest >> 1, dest & 1
        result = q, tuple(tape)  # sealed output, never touched by rewind
        for r in range(t-1,-1,-1):
            side = r & 1
            for j in (range(w) if side else range(w-1,-1,-1)):
                old = undo[side][2*q+tape[j]]
                if not (fault == 'repair' and r == 0 and j == 0):
                    bank[0] ^= 1 << old
                q, tape[j] = old >> 1, old & 1
        if q != 0 or any(tape[i] != x[i] for i in range(w)):
            raise ValueError("source mismatch")
        return result
    finally:
        meter.free_reg(charge)


def solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter):
    return evaluate(init_bits, t_sweeps, s5, meter, [(1 << 240)-1])
