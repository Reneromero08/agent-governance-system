"""One dirty selector, no replay. A direct rolling frontier also fits.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: adaptive_single_entry
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: PRUNED
REPRO: python3 -B core_wall2_harness.py candidates/cand_treeeval_single_entry.py
"""


def tree(src, h, b, node, tape, audit=None, fault=None):
    """One b-bit continuation per level. Path includes the chosen side."""
    stack = []
    level, pos = h, 0
    while True:
        if audit:
            audit('enter', level, pos, tape[0])
        if level:
            stack.append(0)
            pos = 2*pos + tape[0]
            level -= 1
            continue
        v = src[pos]
        while True:
            if audit:
                audit('exit', level, pos, tape[0])
            if not stack:
                return v
            if stack[-1] == 0:
                stack[-1] = (1 << (b-1)) | (v >> 1)
                tape[0] = v & 1
                pos ^= 1
                break
            first = ((stack.pop() ^ (1 << (b-1))) << 1) | (
                0 if fault == 'erase' else tape[0])
            order = 1 - (pos & 1)
            if fault != 'omit':
                tape[0] = order
            pos >>= 1
            level += 1
            if order:
                v = node(level, pos, v, first, b)
            else:
                v = node(level, pos, first, v, b)


def pair(x, i, tape):
    """Read both words once. Return them in logical order, restore selector."""
    index = 2*i + tape[0]
    high = x[index]
    tape[0] = high & 1
    high >>= 1
    index ^= 1
    second = x[index]
    first = (high << 1) | tape[0]
    tape[0] = 1 - (index & 1)
    return (second, first) if tape[0] else (first, second)


def charge(n, h, b):
    # Two simultaneous frontiers, high, second, reconstructed first, result,
    # lane and two addresses, level, finite controller and one dirty bit.
    return 2*n*b + (b-1) + 3*b + 3*(n-1).bit_length() + h.bit_length() + 5 + 1


def layers(src, h, b, node, meter, tape):
    """Every wrapped pair has two parents. Share the reads between them."""
    n = len(src)
    if n < 2 or n % 2:
        raise ValueError('even frontier required')
    space = charge(n, h, b)
    meter.alloc_reg(space)
    cur = src
    for level in range(1, h+1):
        nxt = [0]*n
        for i in range(n//2):
            l, r = pair(cur, i, tape)
            nxt[i] = node(level, i, l, r, b)
            j = i+n//2
            nxt[j] = node(level, j, l, r, b)
        cur = nxt
    meter.free_reg(space)
    return cur[0]


def solve_tall_skinny_treeeval(leaves, height, b, node_fn, meter):
    tape = [1]
    out = layers(leaves, height, b, node_fn, meter, tape)
    if tape[0] != 1:
        raise AssertionError('not restored')
    return out
