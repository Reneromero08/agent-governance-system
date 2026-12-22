"""Prove access obstructions and price unrestricted relay-only recompilation.

FRAME: readout
OFF-FRAME: local communication on archived binary fields
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_twill.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize new local measurements from observed indistinguishability
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated distributed reads
"""
from collections import Counter
from itertools import combinations
from math import comb

from twill import MODES

PAIRS = tuple(combinations(range(256),2))
OFFSETS = tuple((i,j) for i in range(9) for j in range(9-i))
ALL = (1<<len(PAIRS))-1


def schedules():
    # A waste can always be modeled by retaining the current set for one round
    # for this minimization. More observations cannot raise confusion.
    level = {frozenset([(0,0)])}
    for _ in range(8):
        level = level|{s|{v} for s in level for i,j in s for v in ((i+1,j),(i,j+1))}
    return sorted(tuple(sorted(OFFSETS.index(x) for x in s)) for s in level)


def same(values):
    groups = {}
    for i,x in enumerate(values):
        groups[x] = groups.get(x,0) | (1<<i)
    # Low bit corresponds to pair (0,1), then (0,2), ... , (254,255).
    bits = 0
    for i in range(254,-1,-1):
        bits = (bits<<(255-i)) | (groups[values[i]]>>(i+1))
    assert bits.bit_count()==sum(comb(n,2) for n in Counter(values).values())
    return bits


def shift(v,x,y):
    return [v[((i+y)%16)*16+(j+x)%16] for i in range(16) for j in range(16)]


def oracle(bits,programs):
    equal = [same(shift(bits,*o)) for o in OFFSETS]
    # Prefix intersections are shared between adjacent sorted schedules.
    prev = ()
    stack = [ALL]
    best = len(PAIRS)+1
    for program in programs:
        k = 0
        while k<min(len(prev),len(program)) and prev[k]==program[k]:
            k += 1
        stack = stack[:k+1]
        for i in program[k:]:
            stack.append(stack[-1]&equal[i])
        score = stack[-1].bit_count()
        if score<best:
            best = score
            chosen = program
        prev = program
    blind = ALL
    closure = [ALL]*9
    for i,(x,y) in enumerate(OFFSETS):
        closure[x+y] &= equal[i]
    for i in range(9):
        blind &= closure[i]
        closure[i] = blind
    return best,list(chosen),closure


def replay(bits,result):
    history = [list(bits)]
    assert len(result['commands'])==8
    for p,m in result['commands']:
        old = history[-1]
        assert p in (0,1) and set(m)<=set(old) and m==sorted(set(m))
        mask = set(m)
        sent = [int(v in mask) for v in old]
        reply = shift(sent,1-p,p)
        history.append([2*a+b for a,b in zip(old,reply,strict=True)])
    assert history[-1]==result['final']
    return history


def two_relays(prefix):
    base = same(prefix)
    copies = [[v>>j&1 for v in prefix] for j in range(7)]
    choices = [shift(v,1-p,p) for p in range(2) for v in copies]
    eq = [same(v) for v in choices]
    best = len(PAIRS)
    for v,e in zip(choices,eq,strict=True):
        second = eq+[same(shift(v,1,0)),same(shift(v,0,1))]
        best = min(best,min((base&e&b).bit_count() for b in second))
    return best


def nonlinear(history,ones,t):
    seen = set(history)
    target = set(ones)
    for f in range(1<<(t+1)):
        a = {x for x in seen if (x&f).bit_count()%2}
        if target==a or target==seen-a:
            return False
    return True


def audit(bits,logs,programs):
    full,example,blind = oracle(bits,programs)
    scores = {}
    for name in MODES:
        hist = replay(bits,logs[name])
        scores[name] = [same(row).bit_count() for row in hist]
        if name in ('row','column','alternate','breadth','relay'):
            assert full<=scores[name][-1]
    hist = replay(bits,logs['live'])
    commands = logs['live']['commands']
    observed = [same(row) for row in hist]
    assert all(a&b==b for a,b in zip(observed,blind,strict=True))
    complex_masks = [nonlinear(hist[t],m,t) for t,(p,m) in enumerate(commands)]
    late = two_relays(hist[6])
    witnesses = []
    for t in range(2,9):
        possible = blind[t-1] & ~observed[t]
        if not possible:
            continue
        i,j = PAIRS[(possible&-possible).bit_length()-1]
        p = commands[t-1][0]
        src = shift(list(range(256)),1-p,p)
        a,b = sorted((src[i],src[j]))
        assert hist[t-2][a]==hist[t-2][b] and hist[t-1][a]!=hist[t-1][b]
        idx = a*(511-a)//2+b-a-1
        assert blind[t-2]>>idx&1 and not (blind[t-1]>>idx&1)
        witnesses.append(dict(t=t,receivers=[i,j],senders=[a,b],pairs=possible.bit_count(),
                              both=all(complex_masks[t-2:t])))
    success = scores['live'][-1]<min(full,late) and any(w['both'] for w in witnesses)
    return dict(values=scores,nonlinear=complex_masks,relay=full,best=example,late=late,
                blind=[b.bit_count() for b in blind],links=witnesses,success=success)
