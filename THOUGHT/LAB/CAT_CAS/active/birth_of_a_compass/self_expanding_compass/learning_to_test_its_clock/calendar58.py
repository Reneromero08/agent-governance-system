"""Experiment design. Exchange openings against the weakest periodic tests.

FRAME: bridge
CONSTRUCTION INPUTS: inherited sensor and opening, synthetic signs and erasures, current paid evidence
VERIFICATION INPUTS: fresh solver schedules, target signs and competing buyers
CARRIER: catalytic_tape
REPRO: python -B run58.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an experiment to question the coordinate system itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded signed returns on finite balanced rows
"""
from random import Random

COUNT = 8
BLOCK = 24
SPAN = BLOCK*32
PREFIX = 72
TARGET = COUNT*BLOCK
START = (1<<COUNT)-1
REGULAR = sum(1<<(4*j) for j in range(COUNT))
UNIFORM = sum(1<<j for j in Random(582719).sample(range(32),COUNT))


def encode(x):
    if not 0<x<1<<32 or x.bit_count()!=COUNT:
        raise ValueError("calendar")
    return list(x.to_bytes(4,"little"))


def decode(d):
    x = int.from_bytes(bytes(d),"little")
    if encode(x)!=list(d):
        raise ValueError("program")
    return x


def dates(x):
    for j in range(32):
        if x>>j&1:
            yield from range(j*BLOCK,(j+1)*BLOCK)


def challenges(seed):
    # Calendar-relative potential readings, independent of any proposed policy.
    rng = Random(seed)
    for a in (4,5,6,7):
        yield sum((rng.randrange(8)<a)<<t for t in range(PREFIX+SPAN))


def shifts(plan,mask):
    return mask&(((1<<PREFIX)-1)|sum(1<<(PREFIX+t) for t in dates(plan)))


def repeat_count(bits,h,n,work):
    # OR-fold, one doubling per round. First visits cost one free choice.
    s = h
    work["fold"] += 3*(1+h//64)
    while s<PREFIX+SPAN:
        bits |= bits>>s
        work["fold"] += 2*((PREFIX+SPAN+63)//64)
        s *= 2
    return n-(bits&((1<<h)-1)).bit_count()


def profile(plan,scenes,work):
    records = []
    for j,mask in enumerate(scenes):
        bits = shifts(plan,mask)
        n = bits.bit_count()
        work["prepare"] += (2*TARGET+3)*(1+(PREFIX+SPAN)//64)+4*32
        for h in range(57,640):
            hits = repeat_count(bits,h,n,work)
            records.append((hits,h,j))
    work["summary"] += len(records)*(3+len(records).bit_length())
    records.sort()
    return records


def quality(row,level):
    # First repair blind widths. Then reduce how many tests fall short
    # of the inherited threshold, with less credit beyond double that.
    return (row[0][0],-sum(max(0,level-h) for h,d,i in row),
            sum(min(2*level,h) for h,d,i in row))


def exchange(plan,fail):
    # Adapted from the Flash lag balancing idea. Generate only moves
    # that create a new comparison at the current weakest return.
    _,h,j = fail
    for b in range(32):
        if plan>>b&1:
            continue
        start = PREFIX+b*BLOCK
        windows = range(start,start+BLOCK)
        if not any((0<=u<PREFIX or (PREFIX<=u<PREFIX+SPAN and plan>>((u-PREFIX)//BLOCK)&1))
                   for t in windows for u in (t-h,t+h)):
            continue
        for a in range(32):
            if plan>>a&1:
                yield plan^(1<<a)^(1<<b)


def design(level,scenes,work):
    scores = {}
    def assess(x):
        if x not in scores:
            row = profile(x,scenes,work)
            scores[x] = (quality(row,level),row[0])
        return scores[x]
    x = START
    path = []
    while True:
        score,fail = assess(x)
        moves = sorted(set(exchange(x,fail)))
        work["generate"] += 32*BLOCK*2*9+len(moves)*(8+len(moves).bit_length())
        best = max([x,*moves],key=lambda u:assess(u)[0])
        path.append([x,score,fail,len(moves),len(scores)])
        if x==best:
            return x,path
        x = best
