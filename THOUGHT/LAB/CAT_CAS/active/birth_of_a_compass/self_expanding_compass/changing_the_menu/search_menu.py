"""Diagnose missing interventions, select a search language and relearn the port orientation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the experiment and the interpretation of a port response from archived evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from itertools import combinations,product
from random import Random

from menu_shapes import PARENT,check,development,ident,patterns,prior
from menu_operations import MAX_COMPLETE,content,inherit,match,primitives,purchase

PROGRAMS = list(product(range(3),range(2)))
ARMS = ("learned","parent","frozen","mask","multiply","random","analytic")


def anchor():
    return prior()[1][0]["stable"]


def decoder(pick,revised):
    if pick["kind"]=="mask" and not revised:
        return dict(pick,anchor=anchor())
    return pick


def offer_id(p):
    return ident([p["kind"],p.get("question"),p.get("action")])


def teach():
    sources = list(development())
    previous = [inherit(w,k) for k,w in sources]
    missing = [k for (k,_),p in zip(sources,previous,strict=True) if p["kind"]=="defer"]
    check(len(missing)>=2,"Insufficient evidence to search")
    library = patterns()
    anchors = [q["anchor"] for q in library["shapes"]]
    choices = []
    for (k,w),old in zip(sources,previous,strict=True):
        options = [old]*3
        if old["kind"]=="defer":
            pool = content(w)
            options = [match(w,k,pool,i,anchors) for i in range(3)]
        choices.append([old]+[decoder(options[i],r) for i,r in PROGRAMS])
    # Freeze every proposal before the first observation. Identical
    # experiments receive the same receipt under each decoding policy.
    commitment = ident(choices)
    rows = []
    for (k,w),picks in zip(sources,choices,strict=True):
        receipts = {}
        scores = []
        for p in picks:
            key = offer_id(p)
            if key not in receipts:
                receipts[key] = purchase(w,p,PARENT)
            d = receipts[key]["direction"]
            scores.append(0 if d is None else 1 if p["anchor"]==d else -1)
        rows.append(dict(seed=k,device=ident(vars(w)),picks=picks,trials=receipts,scores=scores))
    check(ident(choices)==commitment,"Unstable training choices")
    totals = [(v.count(1),v.count(-1)) for v in zip(*(r["scores"] for r in rows),strict=True)]
    winner = min(range(len(PROGRAMS)),key=lambda i:(-totals[i+1][0],totals[i+1][1],i))
    right,wrong = totals[winner+1]
    return dict(accepted=right>totals[0][0] and not wrong,library=library,missing=missing,
                primitives=primitives(),commitment=commitment,development=rows,totals=totals,
                winner=winner,programs=PROGRAMS,anchors=anchors)


def geometry(w,options):
    # Analytic control only. Encode every pair of public alternatives
    # that differs in required answer within the same context.
    pairs = [(i,j) for i,j in combinations(range(len(w.roles)),2)
             if w.roles[i][0]==w.roles[j][0] and w.roles[i]!=w.roles[j]]
    separate,side = [],[]
    for _,_,col in options:
        separate.append(sum((col[i]^col[j])<<k for k,(i,j) in enumerate(pairs)))
        side.append(sum(col[i]<<k for k,(i,j) in enumerate(pairs)))
    return (1<<len(pairs))-1,separate,side


def infer(geo,ids):
    entire,split,side = geo
    h = max(ids,key=lambda j:split[j].bit_count())
    todo = entire^split[h]
    two = any((split[a]|split[b])==entire for a,b in combinations(ids,2))
    wait = all(any((need & ~split[a])==0 for a in ids)
               for need in (todo&side[h],todo&~side[h]))
    return int(wait),int(two)


def controls(w,seed,pool):
    width = patterns()["width"]
    def idle(cost):
        return dict(kind="defer",anchor=None,bill=dict(sensor_count=len(pool),complete=cost))
    if len(pool)<width:
        return idle(0),idle(0)
    rng = Random(seed+3901)
    geo = geometry(w,pool)
    for i in range(1,MAX_COMPLETE+1):
        addresses = rng.sample(range(len(pool)),width)
        wait,fixed = infer(geo,addresses)
        p = dict(kind="mask",action=[pool[j][1] for j in addresses],anchor=fixed,
                 bill=dict(sensor_count=len(pool),complete=i))
        if i==1:
            random = p
        if wait!=fixed:
            return random,p
    return random,idle(MAX_COMPLETE)


def propose_all(w,seed,policy):
    old = inherit(w,seed)
    if old["kind"]=="append":
        return dict.fromkeys(ARMS,old)
    index,anchors = policy
    op,revised = PROGRAMS[index]
    pool = content(w)
    def strategy(language):
        return decoder(match(w,seed,pool,language,anchors),revised)
    learned = strategy(op)
    random,analytic = controls(w,seed,[p for p in pool if p[0]<=op])
    return dict(learned=learned,parent=old,frozen=decoder(learned,False),mask=strategy(0),
                multiply=strategy(1),random=random,analytic=analytic)
