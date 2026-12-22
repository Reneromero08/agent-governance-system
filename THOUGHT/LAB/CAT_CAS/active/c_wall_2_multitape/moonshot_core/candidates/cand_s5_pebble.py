"""Restart an earlier slab to obtain one more stream, or pay for a row.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: local_replay_width
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_pebble.py

See ../../riemann_holtz_2612/observer_minimum/PEBBLE.md for the screen.
"""
from math import isqrt


def widths(w,t):
    k = max(w,t,1).bit_length()
    b = isqrt(max(t//2,1)-1)+1
    return b, 6*k+68, 6*k+7*6+10


def slab(src, start, n, block, nested, tables, frame, meter, stats, fault, head_only, original=True):
    # Emit a header followed by a row. A head-only final request ends
    # after discovery. Nested predecessors are consumed through exhaustion.
    size = min(n,block) if not nested else (n-1)%block+1
    width = frame+21*size
    meter.push_frame(width)
    s,inv,right = tables
    seeds = [0]*size
    left = [0]*size
    back = [0]*size
    for d in range(size+int(not head_only)):
        if nested and n > size:
            stream = slab(src,start,n-size,block,True,tables,frame,meter,stats,fault,False)
            first = next(stream)
        else:
            stream = iter(src)
            first = start
        if fault and (n > size or start != s.id_elem):
            first = 0
        for j in range(d):
            left[j] = seeds[j-1] if j else first
            back[j] = seeds[j]
        p = seeds[d-1] if d else first
        prod = s.id_elem
        if d == size:
            yield p
        if stats is not None:
            stats['passes'] += 1
            stats['pairs'] += d
            stats['build'] += int(d < size)
            stats['raw'] += int(original and (not nested or n == size))
        for bit in stream:
            for j in range(d):
                left[j],mid = s.step_lr(left[j],bit)
                bit = mid ^ s.nlR[back[j]]
                back[j] = s.mul[back[j]][inv[mid]]
            if d == size:
                yield bit
            else:
                p,mid = s.step_lr(p,bit)
                prod = s.mul[right[mid]][prod]
        for j in range(d):
            if left[j] != back[j]:
                raise ValueError("turn mismatch")
        if d < size:
            seeds[d] = s.mul[p][prod]
    if head_only:
        yield seeds[-1]
    meter.pop_frame()


def evaluate(x,t,s,meter,nested=False,stats=None,fault=False,head_only=False):
    if head_only and t%2:
        raise ValueError("return requests end on pair boundaries")
    w = len(x)
    b,base,frame = widths(w,t)
    n = t//2
    spill = not nested and n > b
    meter.alloc_reg(base + w*spill)
    right = s.gR0,s.gR1
    inv = s.mul[right[0]].index(0),s.mul[right[1]].index(0)
    tables = s,inv,right
    src = x
    q = s.id_elem
    if spill:
        row = [0]*w
        while n > b:
            batch = slab(src,q,b,b,False,tables,frame,meter,stats,fault,False,src is x)
            q = next(batch)
            for i,bit in enumerate(batch):
                row[i] = bit
            src = row
            n -= b
    if n:
        batch = slab(src,q,n,b,nested,tables,frame,meter,stats,fault,head_only,src is x)
        q = next(batch)
    else:
        batch = iter(x) if not head_only else iter(())
    if t%2:
        def finish():
            nonlocal q
            for v in batch:
                q,y = s.step_lr(q,v)
                yield y
        out = tuple(finish())
    else:
        out = tuple(batch)
    meter.free_reg(base + w*spill)
    return q,out


def solve_balanced_s5_pingpong(init_bits,t_sweeps,s5,meter):
    return evaluate(init_bits,t_sweeps,s5,meter)
