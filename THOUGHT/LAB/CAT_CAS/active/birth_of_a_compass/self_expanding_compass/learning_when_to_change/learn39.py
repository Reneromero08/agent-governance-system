"""Learn a join and a cost-sensitive dispatch tree from a development stream.

FRAME: bridge
CONSTRUCTION INPUTS: paid historical answers, fresh practice oracles and measured work per action
VERIFICATION INPUTS: held-out panels, independently labeled rows and execution ledgers
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which changes to a verified observation repay their cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from random import Random
from collections import Counter
from functools import lru_cache
from operator39 import (port, require, ACTIONS, JOINS, EXPRESSIONS, FEATURES, HALF, Meter,
                        join, step, lookup, solve)
from history38 import replay
from relations import valid


def search(rows):
    # Train on the paid history alone. Each cut of a row must give
    # the same answer. The refutation trace is the version space.
    remaining = list(range(len(JOINS)))
    spent = Counter()
    changes = []
    scores = Counter()
    for index,(x,op,label) in enumerate(rows):
        seq = tuple(a for a in x[::-1] if a)
        if len(seq)<3:
            continue
        anchor,rest = seq[0],seq[1:]
        for k in range(1,len(rest)):
            l,r = rest[:k],rest[k:]
            L,R = {},{}
            meter = Meter(op, len(x))
            ready = all(step(L,u,meter) for u in l) and all(step(R,u,meter) for u in r)
            spent["banks"] += sum(meter.bill())
            if not ready:
                require(not label, "bad partial verdict")
                continue
            kept = []
            for j in remaining:
                local = Meter(op,0)
                got = join(j,L,R,l,r,anchor,local)
                if got==label:
                    kept.append(j)
                charge = 1+sum(local.bill())
                spent["join"] += charge
                scores[j] += charge
            if remaining!=kept:
                changes.append([index,k,len(remaining),len(kept)])
            remaining = kept
            require(remaining,"no expression fits")
    winner = min(remaining,key=lambda i:(scores[i],i))
    print("join",winner,JOINS[winner],EXPRESSIONS[JOINS[winner][0]],remaining,spent,flush=True)
    return winner,dict(tested=len(JOINS),survivors=remaining,changes=changes,
                       costs=dict(spent),scores=[scores[i] for i in remaining])


def practice(reader):
    data = replay(reader)
    # Additional training for economics, never for fitting the join.
    # Interleave dense and sparse balanced rows of comparable sizes.
    rand = Random(390025)
    for n in range(3,13):
        for i in range(24):
            q = (0,8,13,16)[i%4]
            if i%6==0:
                q = n
                a = [1]*n
            elif i%6==1:
                q = 0
                a = [1<<j for j in range(n-1)]+[(1<<(n-1))-1]
            else:
                a = [rand.randrange(1,q or 1<<rand.randint(3,n)) for _ in range(n-1)]
                z = 0
                for x in a:
                    z = (z+x)%q if q else z^x
                a.append((-z)%q if q else z)
            rand.shuffle(a)
            ok,_ = valid(a,q)
            data.append((*port(a,q,3902000+n*100+i),ok))
    return data


def fit_tree(rows):
    # Decision nodes pay a comparison per visit and a first materialization
    # per nontrivial feature. Compare with retaining the cheapest leaf.
    evaluations = Counter()
    @lru_cache(None)
    def best(indices,depth,known):
        n = len(indices)
        costs = list(map(sum,zip(*(rows[i][1] for i in indices))))
        evaluations["leaf"] += len(costs)*n
        plan = min(range(len(costs)),key=costs.__getitem__)
        bill = costs[plan]
        if not depth or n<2:
            return bill,plan
        seen = set()
        for feat in range(len(FEATURES)):
            values = sorted({rows[i][0][feat] for i in indices})
            for t in values[:-1]:
                a,b = [],[]
                for i in indices:
                    (a if rows[i][0][feat]<=t else b).append(i)
                evaluations["predicate"] += n
                paying = not known and bool(feat)
                price = n+(sum(rows[i][0][0] for i in indices) if paying else 0)
                key = (tuple(a),paying)
                if key in seen:
                    continue
                seen.add(key)
                l,left = best(tuple(a),depth-1,known or bool(feat))
                r,right = best(tuple(b),depth-1,known or bool(feat))
                if l+r+price<bill:
                    bill,plan = l+r+price,[feat,t,left,right]
        return bill,plan
    ids = tuple(range(len(rows)))
    fits = [best(ids,k,False) for k in range(3)]
    return fits,dict(evaluations)


def develop(reader,code):
    old = replay(reader)
    rule,recipe = search(old)
    data = practice(reader)
    records = []
    for x,op,correct in data:
        v = lookup([a for a in x if a])
        actions = [solve(code,rule,j,x,op) for j in range(len(ACTIONS))]
        require(all(z[0]==correct for z in actions),"training disagreement")
        records.append((v,[sum(z[1]) for z in actions]))
    pilot, pilot_budget = fit_tree([(v,c[:14]) for v,c in records])
    fits, budget = fit_tree(records)
    best,tree = fits[-1]
    replayed = [solve(code,rule,tree,x,op) for x,op,_ in data]
    require(best==sum(sum(a[1]) for a in replayed),"tree bill")
    costs = list(map(sum,zip(*(row[1] for row in records))))
    print("practice",len(data),list(zip(ACTIONS,costs)),flush=True)
    print("trees",fits,"fitter",budget,flush=True)
    return rule,tree,dict(fits=fits,pilot=pilot,pilot_budget=pilot_budget,
        recipe=recipe,actions=list(ACTIONS),costs=costs,rows=len(data),
        budget=budget,decisions=dict(Counter(str(a[2]) for a in replayed)),matrix=records)
