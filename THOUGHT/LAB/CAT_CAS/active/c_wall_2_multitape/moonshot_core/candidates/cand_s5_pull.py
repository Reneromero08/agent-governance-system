"""Coordinate pullbacks for S5. The harness uses the one-row hybrid.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: recursive_observables
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_pull.py

See ../../riemann_holtz_2612/observer_minimum/PULL.md for the screen.
"""


def ask(source, head, t, j, pred, group, meter, frame, stats, fault, offset):
    # j >= 0 requests tape[j]. Otherwise pred selects a bit of the head.
    # Consume the head continuation here, only bit questions need recursion.
    if t == 0:
        if stats is not None:
            stats[0] += int(j >= 0)
        return source[j] if j >= 0 else (head >> pred) & 1
    meter.push_frame(frame)
    h = group.id_elem
    old = 0
    w = len(source)
    while t:
        t -= 1
        side = (t+offset) & 1
        if side:
            gens = group.gR0, group.gR1
            indices = range(j if j >= 0 else 0, w)
        else:
            gens = group.gL0, group.gL1
            indices = range(j if j >= 0 else w-1, -1, -1)
        for i in indices:
            b = ask(source, head, t, i, 0, group, meter, frame, stats, fault, offset)
            if i == j:
                old = b
                pred = 7+side
            if fault == 'reverse':
                h = group.mul[h][gens[b]]
            else:
                h = group.mul[gens[b]][h]
            if stats is not None:
                stats[1] += 1
        j = -1
    p = group.mul[head][h]
    if stats is not None:
        stats[1] += 1
        stats[2] += int(pred >= 7)
    if pred < 7:
        out = (p >> pred) & 1
    else:
        flip = group.nlR[p] if pred == 8 else group.nlL[p]
        out = flip ^ (old if fault != 'omit' else 0)
    meter.pop_frame()
    return out


def widths(w, t):
    k = max(w+1, t, 8).bit_length()
    # Driver and base call scratch. Three indices plus four head slots,
    # predicate, booleans and return label in each suspended question.
    return 6*k+32, 3*k+40


def evaluate(x, t, group, meter, mode='literal', stats=None, fault=None):
    w = len(x)
    base, frame = widths(w, t)
    if mode == 'direct':
        prefix = t
    elif mode == 'hybrid':
        prefix = max(0, t-1)
    else:
        assert mode == 'literal'
        prefix = 0
    charge = base+(w if prefix else 0)
    meter.alloc_reg(charge)
    source = list(x) if prefix else x
    head = group.id_elem
    for r in range(prefix):
        step = group.step_rl if r & 1 else group.step_lr
        for i in reversed(range(w)) if r & 1 else range(w):
            head, source[i] = step(head, source[i])
    if mode == 'direct':
        result = head, tuple(source)
    else:
        # Tuple builder is the write-only harness destination.
        d, offset = t-prefix, prefix & 1
        q = 0
        for bit in range(7):
            q |= ask(source, head, d, -1, bit, group, meter, frame, stats, fault, offset) << bit
        out = tuple(ask(source, head, d, i, 0, group, meter, frame, stats, fault, offset)
                    for i in range(w))
        result = q, out
    meter.free_reg(charge)
    return result


def solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter):
    return evaluate(init_bits, t_sweeps, s5, meter, 'hybrid')
