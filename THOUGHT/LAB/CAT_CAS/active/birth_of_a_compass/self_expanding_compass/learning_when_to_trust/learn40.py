"""Fit a small signed predictor to practice costs and select it on separate streams.

FRAME: bridge
CONSTRUCTION INPUTS: paired paid traces, current site and logged next-job cost differences
VERIFICATION INPUTS: held-out practice bags, cost of switches and fitted history controls
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from math import prod
from random import Random
import numpy as np
from trust40 import (LIMIT, TERMS, require, relation, vote, encode, decode, width, update,
                     compile_rule, play)
from practice40 import TRAIN, VALID, books


def alphabet(records):
    # Pool symmetric actions, estimate the cheaper direction after each
    # possible site, keep zero for an observed tie or an unseen site.
    gaps = [[] for _ in range(5)]
    for rows in records:
        for _,_,fees,sites in rows:
            for a in (16,17):
                gaps[relation(a,sites[a])].append(fees[33-a]-fees[a])
    stats = [[len(x),sum(x)] for x in gaps]
    return tuple(int(d>n)-int(d < -n) for n,d in stats),stats


def training_rows(records,symbols,behavior=None):
    x,y = [],[]
    rng = Random(4000001)
    if behavior:
        table = compile_rule(behavior)
    for rows in records:
        hist = [0]*LIMIT
        action = 17
        if behavior:
            state = len(table)//2
        for j in range(len(rows)-1):
            if not behavior:
                action = 16+rng.getrandbits(1)
            sig = vote(symbols,action,rows[j][3][action])
            hist = [sig]+hist[:-1]
            x.append(hist)
            # Only practice has both prices. The score favors 17 when
            # method 16 is dearer. Inference never reads this target.
            fees = rows[j+1][2]
            y.append(fees[16]-fees[17])
            if behavior:
                state,action,_,_ = update(table,behavior,state,action,rows[j][3][action])
    return np.array(x,dtype=float).T,np.array(y,dtype=float)


def basis_fit(x,y,linear):
    # Orthogonal matching pursuit. Refit all selected terms after each step.
    # Repeated indices let a nonzero reply gate another observation.
    dim = LIMIT if linear else len(TERMS)
    design = np.array([prod(x[i] for i in term) for term in TERMS[:dim]])
    gram = design@design.T
    target = design@y
    gram.flat[::dim+1] += len(y)/1000
    weights = np.zeros(dim)
    indices = []
    for _ in range(min(dim,12)):
        corr = np.abs(target-gram@weights)/np.sqrt(gram.diagonal())
        corr[indices] = -1
        indices.append(int(corr.argmax()))
        weights[indices] = np.linalg.solve(gram[np.ix_(indices,indices)],target[indices])
        scale = 120/max(abs(weights))
        terms = tuple((i,round(float(weights[i]*scale))) for i in indices if abs(weights[i]*scale)>=.5)
        yield terms


def select(train,valid,symbols,linear):
    history = []
    best = None
    seen = {}
    rows,candidates = 0,0
    # Recollect histories under the current best on practice only. Avoid
    # fitting just the trajectories of the original random demonstrator.
    passes = [training_rows(train,symbols)]
    for step in range(3):
        x = np.hstack([p[0] for p in passes])
        y = np.hstack([p[1] for p in passes])
        for terms in basis_fit(x,y,linear):
            for t in (0,8,24,48,80,120):
                policy = symbols,t,terms
                if policy in seen:
                    continue
                require(decode(encode(policy))==policy,"codec")
                table = compile_rule(policy)
                bills = [play(book,policy,table)[:2] for book in valid]
                key = (sum(v for v,_ in bills),len(terms),width(terms),sum(s for _,s in bills),policy)
                seen[policy] = key
                candidates += 1
                rows += sum(map(len,valid))
                if best is None or key<best:
                    best = key
        history.append(best)
        print("linear" if linear else "products",step,best,flush=True)
        if step<2:
            passes.append(training_rows(train,symbols,best[-1]))
    return best[-1],dict(selected=history,policies=candidates,scored=rows,
                        example_counts=[len(p[1]) for p in passes],
                        selection=sorted(seen.values())[:4])


def fit(code,rule):
    train,t = books(code,rule,TRAIN,96)
    valid,v = books(code,rule,VALID,32)
    symbols,stats = alphabet(train)
    print("training",t,"validation",v,"alphabet",symbols,stats,flush=True)
    linear,l = select(train,valid,symbols,True)
    products,p = select(train,valid,symbols,False)
    combos = dict(linear=linear,products=products)
    fixed = {str(a):sum(r[2][a] for rows in valid for r in rows) for a in (16,17)}
    winner = "linear" if l["selected"][-1]<=p["selected"][-1] else "products"
    chosen = combos[winner]
    require(min(l["selected"][-1][0],p["selected"][-1][0])<min(fixed.values()),"failed validation")
    print("winner",winner,"width",width(chosen[2]),"fixed",fixed,"program",encode(chosen),flush=True)
    return chosen,dict(winner=winner,training=t,validation=v,fixed=fixed,signs=stats,
                  linear=l,products=p,program=encode(chosen),alternative=encode(linear))
