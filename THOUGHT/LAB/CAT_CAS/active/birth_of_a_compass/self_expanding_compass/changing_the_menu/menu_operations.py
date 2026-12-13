"""Form experiment proposals with archived primitives and score them by historical shape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the experiment and the interpretation of a port response from archived evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from dataclasses import replace
from functools import lru_cache
from itertools import combinations,product
from random import Random

from menu_shapes import check,choose,ident,inputs,patterns,prior,pure,signature
from prior_menus import ODD,ALL
from switch_width import prepare as appended,confirm as confirm_append
from sign_functions import groups,fastmenu,acquire
from width_source import parent
from measure_value import observe_trial

LANGUAGES = ("mask","multiply","switch")
LIMIT = 13080
MAX_COMPLETE = 1440


def value(form,x,y):
    kind,t,indices = form
    if kind==0:
        return x
    if kind==1:
        return x^y
    code = sum((y if i else x)<<k for k,i in enumerate(indices))
    return t>>code&1


@lru_cache(None)
def primitives():
    # Apply an inherited three-input operation to each surjection
    # from the input slots onto two wires. Keep no privileged table.
    forms = [(0,0,()),(1,0,())]
    for g in parent()[1][0]:
        for t in groups()[g]:
            forms.extend((2,t,ids) for ids in product((0,1),repeat=3) if len(set(ids))==2)
    known = {}
    for item in forms:
        v = tuple(value(item,x,y) for x,y in product((0,1),repeat=2))
        key = tuple(b^v[0] for b in v)
        if item[0]==2 and ((key[0]==key[1] and key[2]==key[3]) or
                           (key[0]==key[2] and key[1]==key[3])):
            continue
        known.setdefault(key,item)
    return list(known.values())


def content(w):
    raw = [bytes(x) for x in inputs(w)]
    seen = set()
    options = []
    for j,form in enumerate(primitives()):
        kind = form[0]
        pairs = [(k,k) for k in range(len(raw))] if not kind else combinations(range(len(raw)),2)
        mapping = [value(form,x,y) for x,y in product((0,1),repeat=2)]
        for a,b in pairs:
            column = bytes(mapping[(x<<1)+y] for x,y in zip(raw[a],raw[b],strict=True))
            partition = bytes(v^column[0] for v in column)
            if not any(partition) or partition in seen:
                continue
            seen.add(partition)
            options.append((kind,[j,a,b],column))
    return options


def inherit(w,seed):
    rule,index = prior()[1]
    attempt = choose(w,seed,rule,index)
    return dict(kind="append" if attempt["question"] is not None else "defer",
                question=attempt["question"],anchor=rule["stable"],bill=attempt["work"])


def match(w,seed,offers,language,anchors):
    pool = [p for p in offers if p[0]<=language and pure(w,p[2])]
    Random(seed+701233).shuffle(pool)
    pool.sort(key=lambda p:p[0])
    learned = patterns()
    vocabulary = learned["shapes"]
    n = learned["width"]
    work = dict(sensor_count=sum(p[0]<=language for p in offers),kept=len(pool),
                prefix=0,complete=0,limited=False)
    def extend(chosen,alive):
        depth = len(chosen)
        if depth==n:
            check(len(alive)==1,"Ambiguous rule")
            key, = alive
            return dict(kind="mask",action=[pool[i][1] for i in chosen],shape=key,
                        anchor=anchors[key],bill=work)
        for i in range(len(pool)):
            if i in chosen:
                continue
            if work["prefix"]>=LIMIT or work["complete"]>=MAX_COMPLETE:
                work["limited"] = True
                break
            work["prefix"] += 1
            work["complete"] += int(depth+1==n)
            proposed = chosen+[i]
            layout = signature(w,[pool[j][2] for j in proposed])
            viable = [j for j in alive if vocabulary[j]["path"][depth]==layout]
            if viable:
                answer = extend(proposed,viable)
                if answer is not None:
                    return answer
        return None
    proposal = extend([],list(range(len(vocabulary))))
    if proposal is None:
        return dict(kind="defer",anchor=None,bill=work)
    return proposal


def prepare(w,pick,verify=False):
    if pick["kind"]=="defer":
        return None,None
    if pick["kind"]=="append":
        return confirm_append(w,pick["question"]) if verify else (appended(w,pick["question"]),None)
    raw = inputs(w).tolist()
    addresses = fastmenu(w).questions
    rng = Random(ident([vars(w),pick["action"]]))
    built,log = [],[]
    count = 0
    for j,a,b in pick["action"]:
        form = primitives()[j]
        check(0<=a<=b<len(raw) and (a==b)==(form[0]==0),"Unsupported compound")
        mask = addresses[a][1]
        col = []
        for k,(x,y) in enumerate(zip(raw[a],raw[b],strict=True)):
            bit = value(form,x,y)
            deck = ODD[mask] if bit else ALL^ODD[mask]
            col.append(deck)
            if verify:
                readings = [acquire(w.decks[l][k],addresses[l][1],rng.getrandbits(128))
                            for l in ([a,b] if a!=b else [a])]
                count += len(readings)
                used = value(form,int(readings[0][0]<0),int(readings[-1][0]<0))
                out = acquire(deck,mask,rng.getrandbits(128))
                check(bit==used==int(out[0]<0),"Inconsistent switch output")
                log.append((readings,out))
        built.append(tuple(col))
    z = replace(w,decks=tuple(built),prices=(1,)*len(built))
    return z,dict(inputs=count,checks=len(log),trace=ident(log)) if verify else None


def purchase(w,pick,pin):
    z,bill = prepare(w,pick,True)
    if z is None:
        return dict(direction=None)
    direct = observe_trial(z,pin)
    won = direct["won"]
    return dict(outcome=direct,direction=won.index(1) if sum(won)==1 else None,compiled=bill)
