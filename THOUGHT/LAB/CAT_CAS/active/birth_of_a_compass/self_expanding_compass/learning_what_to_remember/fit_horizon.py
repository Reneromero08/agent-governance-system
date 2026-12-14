"""Induce when to change search by comparing complete virtual continuations.

FRAME: bridge
CONSTRUCTION INPUTS: ancestral laws, score grammar, unresolved six-name prefixes and both possible replies
VERIFICATION INPUTS: literal counterfactuals, unused seven-name prefixes and later independent panels
CARRIER: catalytic_tape
REPRO: python -B run_horizon.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to change how the next probe is chosen
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from random import Random
from evidence import ident,check
from horizon_logic import (Forecast,inherited,CONFLICT,FEATURES,development,
                           observe,fixed,tally)


def scores(reader):
    # Give the two prior scores and two plain baselines the same opportunity
    # to become specialists as newly sampled formulas.
    bank = [inherited(reader),CONFLICT,(1,2,1,2,0),(1,0,0,2,1)]
    draw = Random(987611)
    while len(bank)<32:
        a,b,c = (draw.choice((0,0,1,2,5,13)) for _ in range(3))
        proposal = (a,b,c,draw.randrange(8),draw.randrange(3))
        if (a or b or c) and proposal not in bank:
            bank.append(proposal)
    return bank


def total(seq):
    return tuple(map(sum,zip(*seq,strict=True)))


def fit_feature(feature,obs,table,means,bank):
    # Partition the fixed-score outcomes at this observable. Once partitioned,
    # the best left and right programs are independent lexicographic maxima.
    buckets = {}
    for j,x in enumerate(obs):
        buckets.setdefault(x[feature],[]).append(j)
    sums = [(0,)*4]*len(bank)
    best = None
    for x in sorted(buckets)[:-1]:
        sums = [tally(s,total(row[j] for j in buckets[x]))
                for s,row in zip(sums,table,strict=True)]
        if x>255:
            continue
        others = [tuple(u-v for u,v in zip(mu,s,strict=True))
                  for mu,s in zip(means,sums,strict=True)]
        left = max(range(len(bank)),key=sums.__getitem__)
        right = max(range(len(bank)),key=others.__getitem__)
        value = tally(sums[left],others[right])
        code = (feature,x,0)+bank[left]+bank[right]
        if best is None or value>best[0]:
            best = value,code
    return best


def delta(a,b):
    return [sum(i[0]-j[0]==v for i,j in zip(a,b,strict=True)) for v in (-1,0,1)]


def propose(reader):
    model,roots = development(reader,6)
    driver = Forecast(model)
    jobs = [(state,left,k) for log,state,left in roots for k in range(2,7)]
    obs = [observe(model,state,k) for state,left,k in jobs]
    bank = scores(reader)
    def play(rule):
        return [driver.plan(rule,*job)[:4] for job in jobs]
    table = [play(fixed(s)) for s in bank]
    means = [total(row) for row in table]
    which = max(range(len(bank)),key=means.__getitem__)
    base = fixed(bank[which])
    record = [(means[which],base)]
    print('fixed',len(roots),record[0],flush=True)
    work = list(driver.work)
    for i in range(len(FEATURES)):
        fit = fit_feature(i,obs,table,means,bank)
        if fit:
            planned,rule = fit
            repeated = rule[:2]+(1,)+rule[3:]
            record += [fit,(total(play(repeated)),repeated)]
    utility,winner = max(record,key=lambda pair:pair[0])
    chosen = play(winner)
    check(total(chosen)==utility,'Simulated split failed')
    # Record which old failures were repaired and which were introduced,
    # with full disagreement families recoverable from the prefixes.
    rows = [table[0],table[which],chosen]
    events = []
    for i,job in enumerate(jobs):
        bits = [row[i][0] for row in rows]
        if len(set(bits))>1:
            events.append((i//5,job[2],bits,obs[i][winner[0]]))
    study = dict(model=ident(reader),bank=bank,utilities=means,restrictions=record,
                 fixed=base,selected=winner,value=utility,comparisons=events,
                 roots=roots,table=ident(table),work=[work,driver.work],
                 differences=[delta(chosen,b) for b in rows[:2]])
    print('winner',utility,winner,study['differences'],flush=True)
    return list(winner),study
