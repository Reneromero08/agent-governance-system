"""Plan the first experiment before the simulator reveals any outcome.

FRAME: bridge
CONSTRUCTION INPUTS: visible rows, inherited calibration, goal, two local readings, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run83.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, select experiments by attainable repairs after failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from fractions import Fraction
from typing import NamedTuple
from reader82 import BITS, FAIL, models, joint, old


class Plan(NamedTuple):
    p: int
    pair: int
    value: int
    partner: int
    follow: tuple


def table_for(target, guard):
    plans = []
    pairs = {}
    for a in BITS:
        u, v = target[a], guard[a]
        options = [i for i in BITS if i != a]
        # Joint mass for failure pattern h and repair by i.
        rows = [{i:u[h//2][i]*v[h%2][i] for i in options} for h in FAIL]
        # Marginal success of a by summing over a different first experiment.
        b = options[0]
        p = sum(d[a] for d in target[b])*sum(d[a] for d in guard[b])
        for i in options:
            pairs[a,i] = p + sum(row[i] for row in rows)
            if i<a and pairs[i,a] != pairs[a,i]:
                raise ValueError("asymmetric pair")
        partner = max(options,key=lambda i:pairs[a,i])
        follow = tuple(max(row,key=row.get) for row in rows)
        plans.append(Plan(p,pairs[a,partner],p+sum(max(r.values()) for r in rows),
                          partner,follow))
    return plans


def choose(rows, fit, independent):
    f = old.features(rows)
    terms = [models(rows,j,independent) for j in range(6)]
    weights = [4*sum(w for w,_ in ts) for ts in terms]
    changes, stable = [[[joint(ts,a,y) for a in BITS] for ts in terms] for y in (1,0)]
    for t,g in old.PAIRS:
        scale = weights[t]*weights[g]
        plans = table_for(changes[t],stable[g])
        if not all(0<=z.p<=z.pair<=z.value<=scale for z in plans):
            raise ValueError("probability")
        a = max(BITS,key=lambda i:(plans[i].value,plans[i].pair,plans[i].p))
        e = max(BITS,key=lambda i:(plans[i].pair,plans[i].value,plans[i].p))
        greedy = max(BITS,key=lambda i:plans[i].p)
        scores = [Fraction(*fit.get(k,[1,2])) for k in old.keys(f,t,g,"full")]
        inherited = scores.index(max(scores))
        yield t,g,scale,plans,(a,e,greedy,inherited,e,a)
