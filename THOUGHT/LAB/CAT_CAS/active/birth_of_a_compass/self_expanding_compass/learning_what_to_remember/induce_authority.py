"""Learn a permission rule from solvable and unsolvable abstract states.

FRAME: bridge
CONSTRUCTION INPUTS: inherited recurrence, planning games and a small predicate language
VERIFICATION INPUTS: independent proof, counterfactual tests and fresh evaluations
CARRIER: catalytic_tape
REPRO: python -B run_authority.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when changing question generators preserves a guarantee
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied arithmetic and strategy language with two inversions
"""
from itertools import combinations_with_replacement,product
from evidence import check,ident
from infer_pruning import solves
from capacity_grammar import prices


def permission(rule,has,charge,k):
    first,metric,time,scale,op = rule
    a = (False,True,has,not has)[first]
    b = charge(metric,max(0,k-time))>1<<max(0,k-scale)
    return (a or b,a and b,a!=b)[op]


def games(reader):
    recurrence = reader[25][5]
    for k in range(1,6):
        for n in range(1,6):
            for credits in combinations_with_replacement(range(3),n):
                def charge(metric,h):
                    values = prices(recurrence,h)
                    terms = [values[3-c] for c in credits]
                    return (len(terms),sum(terms),max(terms),sum(c+1 for c in credits))[metric]
                has = n!=1
                # No live small support needs no success. In that case
                # the only group is the pooled refusal outcome.
                protected = has and solves(credits,k)
                yield (k,credits,has,protected),charge


def induce(reader):
    rules = list(product(range(4),range(4),range(3),range(3),range(3)))
    records = {rule:[0,0,None] for rule in rules}
    trials = []
    for sample,charge in games(reader):
        k,credits,has,guard = sample
        trials.append(sample)
        for rule in rules:
            if permission(rule,has,charge,k):
                entry = records[rule]
                entry[int(guard)] += 1
                if guard and entry[2] is None:
                    entry[2] = sample
    safe = [(x[0],rule) for rule,x in records.items() if not x[1]]
    score,choice = min(safe,key=lambda t:(-t[0],t[1]))
    winners = [rule for points,rule in safe if points==score]
    check(score>0,'No safe permission')
    facts = dict(cases=len(trials),protected=sum(s[-1] for s in trials),solved=ident(trials),
                 trials=sorted(records.items()),safe=len(safe),best=winners,changed=score)
    print('authority',len(trials),facts['protected'],len(safe),len(winners),winners[:5],score,
          flush=True)
    return list(choice),facts
