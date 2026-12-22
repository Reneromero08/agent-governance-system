"""Omit a bit only if recoverable from all possible preceding heads.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: conditional_regeneration
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_unary.py

Screen in ../../riemann_holtz_2612/observer_minimum/UNARY.md.
"""


def options(step, states, stats, kind):
    choices = ([], [])
    for q in states:
        for bit in (0, 1):
            p, y = step(q, bit)
            # Distinct (head,bit) pairs yield distinct (next head,write).
            choices[y].append(p)
    if stats is not None:
        stats[kind] += 2*len(states)
    return choices


def advance(selected, fault):
    if not selected:
        raise ValueError("impossible symbol")
    if fault:
        return selected[:1]
    return selected if len(selected) <= 2 else None


def last(code, start, step, length, limit, stats, fault):
    if length > limit:
        if stats is not None:
            stats['read'] += 1
        return code.pop()
    states = (start,)
    pos = 0
    for i in range(length):
        choices = options(step,states,stats,'decode')
        stored = bool(choices[0] and choices[1])
        if stored:
            bit = code[pos]
            pos += 1
            if stats is not None:
                stats['read'] += 1
        else:
            bit = int(not choices[0])
        states = advance(choices[bit],fault)
    if pos != len(code):
        raise ValueError("prefix mismatch")
    if stored:
        code.pop()
    return bit


def registers(w,t):
    # Driver and decoder indices, two live possibility lists, four
    # destinations, start/current heads, step scratch, flags and control.
    return 10*max(w,t,1).bit_length()+12*7+16


def calculate(x,t,s,meter,stats=None,fault=False,cold=False):
    w = len(x)
    fixed = registers(w,t)
    meter.alloc_reg(fixed)
    q = s.id_elem
    code = []
    answer = []
    for r in range(t):
        step = s.step_rl if r%2 else s.step_lr
        writing = r+1 < t or (not cold and r%2)
        start = q
        states = (q,)
        limit = w
        new = []
        for i in range(w):
            if r:
                before = len(code)
                b = last(code,prior,previous,w-i,stop,stats,fault)
                meter.free_reg(before-len(code))
            else:
                b = x[i]
            q,bit = step(q,b)
            if not writing:
                if not cold:
                    answer.append(bit)
                continue
            stored = True
            if states:
                choices = options(step,states,stats,'encode')
                stored = bool(choices[0] and choices[1])
                states = advance(choices[bit],fault)
                if states is None:
                    limit = i+1
            if stored:
                new.append(bit)
                meter.alloc_reg(1)
            if stats is not None:
                stats['stored' if stored else 'omitted'] += 1
        if code:
            raise ValueError("unused symbols")
        code,prior,previous,stop = new,start,step,limit
    if t%2 == 0 and not cold and t:
        for length in range(w,0,-1):
            before = len(code)
            answer.append(last(code,prior,previous,length,stop,stats,fault))
            meter.free_reg(before-len(code))
    meter.free_reg(fixed)
    return q,tuple(answer)


def solve_balanced_s5_pingpong(init_bits,t_sweeps,s5,meter):
    return calculate(init_bits,t_sweeps,s5,meter)
