"""Adaptive compilation and design from visible calibration responses.

FRAME: readout
OFF-FRAME: destructive comparison of archived signals with no reset during a decision
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_assay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, construct adaptive experiments from acquired calibration data
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated consuming reads
"""
from functools import cache
from itertools import combinations
from math import comb
from random import Random

MODES = ('live','frozen','direct','breadth','random')
TRIPLES = tuple(combinations(range(9),3))
ALL = (1<<84)-1
START = sum(1<<j for j,(a,b,c) in enumerate(TRIPLES) if c-a==2)
PEOPLE = (1<<24)-1


def schedules(a,b):
    if b==a+1:
        yield ()
    for k in range(a+1,b):
        for left in schedules(a,k):
            for right in schedules(k,b):
                yield left+right+(TRIPLES.index((a,k,b)),)


TREES = tuple(schedules(0,8))
MASKS = tuple(sum(1<<j for j in t) for t in TREES)
assert len(set(MASKS))==len(MASKS)==429


def actions(cuts):
    ends = [0]+[j for j in range(1,8) if cuts>>(j-1)&1]+[8]
    for a,b,c in zip(ends,ends[1:],ends[2:]):
        j = TRIPLES.index((a,b,c))
        keep = sum(1<<TRIPLES.index(t) for t in combinations(ends,3) if b not in t)
        yield 1<<j,j,cuts^(1<<(b-1)),keep


OPS = tuple(tuple(actions(c)) for c in range(128))


def columns(rows):
    return tuple(sum(((r>>j)&1)<<i for i,r in enumerate(rows)) for j in range(84))


def optimizer(cols,trace=False):
    # A child has no access to any comparison touching an erased boundary.
    picks = {}
    @cache
    def visit(cuts,g,available):
        if g & (g-1)==0:
            return 0
        best = comb(g.bit_count(),2)
        for bit,j,nxt,keep in OPS[cuts]:
            if bit & available:
                one = g & cols[j]
                future = available & keep
                cost = visit(nxt,g^one,future)
                if cost >= best:
                    continue
                cost += visit(nxt,one,future)
                if cost < best:
                    best = cost
                    if trace:
                        picks[cuts,g,available] = (j,nxt,future,one)
                    if not best:
                        break
        return best

    def tree(cuts,g,bank):
        if (cuts,g,bank) not in picks:
            return None
        j,nxt,b,one = picks[cuts,g,bank]
        return [j,tree(nxt,g^one,b),tree(nxt,one,b)]

    def run(bank):
        loss = visit(127,PEOPLE,bank)
        return [loss,tree(127,PEOPLE,bank)] if trace else loss
    return run,visit.cache_clear


def forecasts(visible,bank,practice):
    rng = Random(56001)
    neighbors = {x:sorted(practice,key=lambda p:((x^p)&bank).bit_count())[:8]
                 for x in set(visible)}
    return tuple(tuple(x | (rng.choice(neighbors[x]) & ~bank)
                       for x in sorted(visible)) for _ in range(3))


def designer():
    # Memoize deterministic calculations. Scores never depend on true future columns.
    @cache
    def decision(worlds,bank,prior,direct):
        choices = [(i,bank|mask) for i,mask in enumerate(MASKS) if i not in prior]
        score = [0]*429
        for world in worlds:
            if direct:
                differences = [x^y for x,y in combinations(world,2)]
                for i,m in choices:
                    score[i] += sum(not (d&m) for d in differences)
            else:
                evaluate,clear = optimizer(columns(world))
                for i,m in choices:
                    score[i] += evaluate(m)
                clear()
        return min(choices,key=lambda it:(score[it[0]],-it[1].bit_count(),it[0]))[0]
    return decision


def acquire(mode,practice,observe,decide):
    rng = Random(56002)
    bank,prior = START,()
    seen = observe(START)
    history = []
    previous = None
    for _ in range(4):
        assert all(x&~bank==0 for x in seen)
        options = [i for i in range(429) if i not in prior]
        sham = None
        if mode=='random':
            i = rng.choice(options)
        elif mode=='breadth':
            i = max(options,key=lambda k:(MASKS[k]&~bank).bit_count())
        else:
            if mode=='live' and previous:
                sham = decide(previous,bank,prior,False)
            if mode!='frozen' or not previous:
                previous = forecasts(seen,bank,practice)
            i = decide(previous,bank,prior,mode=='direct')
        prior += (i,)
        bank |= MASKS[i]
        response = observe(MASKS[i])
        seen = tuple(a|b for a,b in zip(seen,response,strict=True))
        run,clear = optimizer(columns(seen),True)
        loss,device = run(bank)
        clear()
        history.append(dict(index=i,sham=sham,loss=loss,device=device,
                            replies=[columns(response)[j] for j in TREES[i]]))
    return history
