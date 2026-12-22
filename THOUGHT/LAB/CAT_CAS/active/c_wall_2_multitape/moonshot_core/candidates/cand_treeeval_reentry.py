"""Reopen a grandchild only while the requested output is ambiguous.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: selective_reentry
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: PRUNED
REPRO: python3 -B core_wall2_harness.py candidates/cand_treeeval_reentry.py
"""


def combine(op, h, i, x, y, side, b):
    return op(h, i, y, x, b) if side else op(h, i, x, y, b)


def replay(src, b, op, h, i, depth):
    if not depth:
        return src[i]
    x = replay(src, b, op, h-1, 2*i % len(src), depth-1)
    y = replay(src, b, op, h-1, (2*i+1) % len(src), depth-1)
    return op(h, i, x, y, b)


def visit(src, b, op, h, i, depth, tape, audit=None, fault=None):
    """A None tape selects the direct fixed-order control."""
    if audit:
        audit('enter', depth, tape)
    if depth <= 1:
        result = replay(src, b, op, h, i, depth)
    else:
        side = 0 if tape is None else tape[0]
        first = visit(src, b, op, h-1, (2*i+side) % len(src), depth-1, tape, audit, fault)
        if tape is not None:
            tape[0] = (first >> 1) & 1
            tag = ((first >> 2) << 1) | (1-side)
        else:
            tag = first >> 1
        del first, side
        next_side = 1 if tape is None else tag & 1
        second = visit(src, b, op, h-1, (2*i+next_side) % len(src), depth-1, tape, audit, fault)
        side = 1-next_side
        if tape is None:
            prefix = tag << 1
        else:
            prefix = ((tag >> 1) << 2) | (0 if fault == 'erase' else tape[0] << 1)
            if fault != 'omit':
                tape[0] = side
        result = combine(op, h, i, prefix, second, side, b)
        alt = combine(op, h, i, prefix+1, second, side, b)
        parts = 0
        if result != alt:
            j = (2*i+side) % len(src)
            which = second & 1
            x = replay(src, b, op, h-2, (2*j+which) % len(src), depth-2)
            parts = 1
            mask = 0
            for y in range(1 << b):
                v = combine(op, h-1, j, x, y, which, b)
                if v >> 1 == prefix >> 1:
                    mask |= 1 << (v & 1)
                    if mask == 3:
                        break
            if mask == 3 or not mask:
                y = replay(src, b, op, h-2, (2*j+1-which) % len(src), depth-2)
                mask = 1 << (combine(op, h-1, j, x, y, which, b) & 1)
                parts = 2
            if mask == 2:
                result = alt
        if audit:
            audit(parts, depth, tape)
    if audit:
        audit('return', depth, tape)
    return result


def charge(n, h, b):
    # Two frontiers, one dirty bit, level/lane control, two-level descent.
    # Public sizes. Model addresses and counters explicitly. No lookup ROM.
    a, l = (n-1).bit_length(), h.bit_length()
    frame = a + l + 2 + (b-1) + 1 + 3
    scratch = 8*b + 2*a + 10
    return 2*n*b + 1 + a + 2*l + 4 + 3*frame + scratch


def layers(src, height, b, op, meter, tape):
    space = charge(len(src), height, b)
    meter.alloc_reg(space)
    cur = src
    for base in range(0, height, 2):
        k = min(2, height-base)
        nxt = [0]*len(src)
        for i in range(len(src)):
            nxt[i] = visit(cur, b, op, base+k, i, k, tape)
        cur = nxt
    meter.free_reg(space)
    return cur[0]


def solve_tall_skinny_treeeval(leaves, height, b, node_fn, meter):
    tape = [1]
    root = layers(leaves, height, b, node_fn, meter, tape)
    if tape[0] != 1:
        raise AssertionError('restore failed')
    return root
