"""Keep frame and action hypotheses joint until the terminal policy agrees.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_consequence.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 action transfer from local consequences without cross-observer event pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic observers and a common transition law
"""
from collections import defaultdict
from reference import maps, move


def adjacency(toggles):
    n = len(toggles[0])
    return [[int(any(t[i]==j for t in toggles)) for j in range(n)]
            for i in range(n)], ()


def propose(source, local, motors, rule):
    """Return all possible receiver transition and policy tables, with provenance."""
    for p in maps(adjacency(source),adjacency(local)):
        msg = move(rule,p)
        for flip in (0,1):
            # The other motor is the inverse, so the first determines both.
            effects = move(tuple(p[v] for v in motors[flip]),p)
            yield effects,tuple(b^flip for b in msg),msg,flip


def branches(rows,i):
    groups = defaultdict(list)
    for row in rows:
        groups[row[0][i]].append(row)
    return groups


def disagreement(rows):
    # Number of still plausible unordered pairs requiring different policies.
    counts = defaultdict(int)
    for _,policy,_,_ in rows:
        counts[policy] += 1
    return (len(rows)**2-sum(n*n for n in counts.values()))//2


def inquire(rows,budget,fixed=False):
    """Yield (survivors, observations, local policy or None) for each transcript."""
    if not disagreement(rows):
        yield rows,(),rows[0][1]
        return
    if not budget:
        yield rows,(),None
        return
    places = range(len(rows[0][0]))
    def residual(i):
        costs = [disagreement(g) for g in branches(rows,i).values()]
        return max(costs),sum(costs),i
    i = len(rows[0][0])-budget if fixed else min(places,key=residual)
    for reply,group in branches(rows,i).items():
        for left,rest,policy in inquire(group,budget-1,fixed):
            yield left,((i,reply),)+rest,policy


def resolve(rows,observations):
    survivors = {policy for effects,policy,_,_ in rows
                 if all(effects[i]==v for i,v in observations)}
    if not survivors:
        return 'inconsistent'
    if len(survivors)>1:
        return 'ambiguous'
    return survivors.pop()
