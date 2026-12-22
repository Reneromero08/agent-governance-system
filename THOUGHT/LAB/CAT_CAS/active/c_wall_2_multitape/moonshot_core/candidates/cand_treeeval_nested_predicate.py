"""Adaptive nested two-bit predicate evaluation.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: nested_predicate_reuse
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: PRUNED
REPRO: python3 -B core_wall2_harness.py candidates/cand_treeeval_nested_predicate.py
"""
from __future__ import annotations


def toggle(src, b, node, top, depth, root, bit, cells, audit=None, fault=None, meter=None):
    """XOR one result bit into cells[2]. Cells 0 and 1 are arbitrary.

    Pack one live continuation into a (b+4)-bit word per level.
    No function/closure per pending predicate. Rebuild it on the leaf.
    """
    stack = []
    n, q = len(src), 1 << b
    level, pos, target, step = top, root, 2, 0
    while True:
        if level == top-depth:
            v = src[pos % n]
            if audit is not None:
                audit('probe', level, pos, target, cells)
            j, a = len(stack), pos
            while j:
                j -= 1
                a >>= 1
                frame = stack[j]
                if not frame & 1:
                    v = int(v == frame >> 4)
                    break
                v = node(top-j, a % n, frame >> 4, v, b)
                if audit is not None:
                    audit('node', level, pos, target, cells)
            else:
                v = (v >> bit) & 1
            cells[target] ^= v
        elif step < 4*q:
            phase = step & 3
            s = int(target == 0)
            if (phase == 3 and fault == 'omit') or (
                    not phase & 1 and not cells[s] and fault != 'always'):
                step += 1
                continue
            if audit is not None:
                audit('right' if phase & 1 else 'left', level, pos, target, cells)
            if meter is not None:
                meter.push_frame(b+4)
            stack.append(((step >> 2) << 4) | (target << 2) | phase)
            if phase & 1:
                target = s
            pos = 2*pos + (phase & 1)
            level -= 1
            step = 0
            continue
        if audit is not None:
            audit("exit", level, pos, target, cells)
        if not stack:
            return
        frame = stack.pop()
        if meter is not None:
            meter.pop_frame()
        step = ((frame >> 4) * 4 + (frame & 3)) + 1
        target = (frame >> 2) & 3
        level += 1
        pos >>= 1


def budget(n, h, b, k):
    # Abstract bounded registers. One primitive node evaluation.
    # 2 dirty, b output, v and row, step, frame scratch, bit index.
    # Base/top/current, loop lane, pos and its ancestor, j/depth,
    # target/s, phase, finite control. Read-only dimensions are public.
    w = (n-1).bit_length()
    return (2*n*b + 2 + 3*b + b+3 + b+4 + b.bit_length()
            + 3*(h+1).bit_length() + w + 2*(w+k) + 2*k.bit_length()
            + 3 + 2 + 5)


def blocked(leaves, height, b, node, meter, cells):
    n = len(leaves)
    width = min(2, height)
    charge = budget(n, height, b, width)
    meter.alloc_reg(charge)
    cur = list(leaves)
    base = 0
    while base < height:
        k = min(2, height-base)
        top = base+k
        nxt = [0]*n
        for lane in range(n):
            for bit in range(b):
                cells[2] = 0
                toggle(cur, b, node, top, k, lane, bit, cells, meter=meter)
                nxt[lane] |= cells[2] << bit
        cur = nxt
        base = top
    meter.free_reg(charge)
    return cur[0]


def solve_tall_skinny_treeeval(leaves, height, b, node_fn, meter):
    # Interface has no dirty argument. All seeds are replayed separately.
    cells = [1, 0, 0]
    out = blocked(leaves, height, b, node_fn, meter, cells)
    if cells[0] != 1 or cells[1] != 0:
        raise AssertionError("restore")
    return out
