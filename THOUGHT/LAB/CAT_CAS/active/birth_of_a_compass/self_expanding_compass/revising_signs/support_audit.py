"""Retrospective minimum number of existing signs for one added binary diagnostic.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn from the mistakes of the ranking that selects the next sign operation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import Counter
from dataclasses import replace
from itertools import combinations
from random import Random
import sys

from revision import ROOT,check,digest,ident
from sign_worlds import sources
from sign_functions import ODD,ALL
from prior_menus import acquire,fastmenu
from native_revision import PLANS,cli,load,save
from ceiling import analyze
from measure_value import observe_trial

PIN = "ccf534d0b7a5760f8c537bec6be00f668110786917515a21b4b0ad8a5e5cedc5"


def options(w,words):
    # Within each context choose two of the four responses for the
    # positive branch. A useful supplemental question must reach this
    # balanced bound, because an existing question already reaches it.
    labels = sorted(set(g for g,y in w.roles))
    check(len(labels)==8 and all(w.roles.count((g,y))==2 for g in labels for y in range(4)),
          "Wrong stress cells")
    pool = []
    for g in labels:
        rows = [[i for i,r in enumerate(w.roles) if r==(g,y)] for y in range(4)]
        group = []
        for u,v in combinations(range(4),2):
            # A second sensor works on this branch iff each answer's
            # two copies agree and the answers have opposite signs.
            a,b = rows[u]
            c,d = rows[v]
            follow = (words[a]^words[c]) & ~(words[a]^words[b]) & ~(words[c]^words[d])
            positive = rows[u]+rows[v]
            negative = [i for y,row in enumerate(rows) if y!=u and y!=v for i in row]
            group.append((positive,negative,follow))
        pool.append(group)
    return pool


def solve(pool,words,subset):
    mask = sum(1<<j for j in subset)
    symbols = [1<<(v&mask) for v in words]
    def join(rows):
        a,b,c,d = rows
        return symbols[a]|symbols[b]|symbols[c]|symbols[d]
    choices = []
    for group in pool:
        branch = []
        for yes,no,follow in group:
            p,q = join(yes),join(no)
            if not p&q:
                branch.append((p,q,follow))
        if not branch:
            return None
        choices.append(branch)
    choices.sort(key=len)
    # Prefixes are compatible precisely when no input signature has
    # been assigned both signs. Each path retains the second questions
    # that can still serve every selected pair in the positive branch.
    def extend(i,p,q,available):
        if i==len(choices):
            return None if available else p
        for y,n,e in choices[i]:
            if p&n or q&y:
                continue
            found = extend(i+1,p|y,q|n,available&e)
            if found is not None:
                return found
        return None
    found = extend(0,0,0,-1)
    if found is None:
        return None
    return [int(bool(x&found)) for x in symbols]


def audit(w,seed):
    width = len(w.decks)
    check(width==10 and all(len(set(c))==2 for c in w.decks),"Unexpected input count")
    base = analyze(w)(list(range(width)))[1]
    check(base==[1,1],"Original ambiguity")
    words = [sum(int(v==col[0])<<j for j,(v,col) in enumerate(zip(row,w.decks,strict=True)))
             for row in zip(*w.decks,strict=True)]
    pool = options(w,words)
    checked = []
    for size in range(width+1):
        trials = 0
        for subset in combinations(range(width),size):
            trials += 1
            bits = solve(pool,words,subset)
            if bits is None:
                continue
            observed = {}
            for word,bit in zip(words,bits,strict=True):
                key = sum((word>>a&1)<<j for j,a in enumerate(subset))
                check(observed.setdefault(key,bit)==bit,"Nonfunctional witness")
            table = sum(v<<k for k,v in observed.items())
            # Preserve the same permitted four-frame tap as the first
            # source while realizing the proposed truth table.
            address = fastmenu(w).questions
            mask = address[0][1]
            col = tuple(ODD[mask] if v else ALL^ODD[mask] for v in bits)
            rng = Random(seed+2019412)
            signs = []
            for k,deck in enumerate(col):
                signals = [acquire(w.decks[i][k],address[i][1],rng.getrandbits(128))
                           for i in subset]
                key = sum(int(s==address[i][3][0])<<j
                          for j,(i,(s,_)) in enumerate(zip(subset,signals,strict=True)))
                out = acquire(deck,mask,rng.getrandbits(128))
                check((table>>key&1)==int(out[0]<0),"Witness input failed")
                signs.append([signals,out])
            z = replace(w,decks=(col,)+w.decks,prices=(1,)+w.prices)
            check(analyze(z)(list(range(width+1)))[1]==[0,1],"Failed independent witness")
            receipt = observe_trial(z,PIN)
            check(receipt["won"]==[0,1],"Invalid witness on tape")
            return dict(seed=seed,lower=checked,minimum=size,trials=trials,subset=subset,
                        table=hex(table),pinned_inputs=len(observed),receipt=receipt,
                        signals=ident(signs))
        checked.append(trials)
    return dict(seed=seed,lower=checked,minimum=None)


def run(write):
    data = load("plans.holo",PLANS,PIN)
    rows = []
    for (level,seed,w),r in zip(sources(),data["rows"],strict=True):
        if level!=4:
            continue
        check(r["seed"]==seed and not r["ceiling"]["best"],"Different stress source")
        rows.append(audit(w,seed))
    check(len(rows)==64,"Missing devices")
    print("Minimum inputs",Counter(r["minimum"] for r in rows))
    save("support.json",dict(plans=PIN,rows=rows),write)


if __name__=="__main__":
    run(*cli(0))
