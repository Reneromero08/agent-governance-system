"""Realize partial input tables using only the restored switch, constants and signs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer generative constraints on questions and identify a hidden assignment of planners
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from dataclasses import replace
from functools import lru_cache
from itertools import permutations
from random import Random

from width_source import ALL,check,fastmenu,groups,ident,parent
from prior_menus import ODD,acquire
from project_signs import words_for


@lru_cache(None)
def gate():
    selected = parent()[1][0]
    for k in selected:
        for f in groups()[k]:
            for perm in permutations(range(3)):
                for flips in range(8):
                    g = f,perm,flips
                    if all(apply(g,x&1,x>>1&1,x>>2)==(x>>(1+(x&1))&1) for x in range(8)):
                        return g
    raise ValueError("No inherited switch")


def apply(g,b,left,right):
    f,perm,flip = g
    xs = b,left,right
    at = sum(xs[i]<<j for j,i in enumerate(perm))
    return f>>(flip^at)&1


def circuit(proposal):
    size = len(proposal["support"])
    entries = dict(proposal["table"])
    check(len(entries)==len(proposal["table"]) and set(entries.values())=={0,1}
          and all(0<=j<2**size for j in entries),"Bad question")
    # Unobserved combinations remain outside the declared domain.
    def make(bit,rows):
        values = {v for j,v in rows}
        if not rows:
            return 0
        if len(values)==1:
            return rows[0][1]
        check(bit<size,"Conflicting bits")
        left,right = (make(bit+1,[(j,v) for j,v in rows if j>>bit&1==b]) for b in (0,1))
        return left if left==right else (bit,left,right)
    return make(0,list(entries.items())),frozenset(entries)


def run_gate(compiled,code):
    tree,valid = compiled
    if code not in valid:
        return None
    def walk(node):
        if isinstance(node,int):
            return node
        k,l,r = node
        return apply(gate(),code>>k&1,walk(l),walk(r))
    return walk(tree)


def prepare(w,q):
    support = q["support"]
    check(support==sorted(set(support)) and support and 0<=support[0]
          and support[-1]<len(w.decks),"Bad input list")
    circuit_q = circuit(q)
    def output(x):
        code = sum((x>>i&1)<<j for j,i in enumerate(support))
        sign = run_gate(circuit_q,code)
        check(sign is not None,"Unseen signature")
        return sign
    col = [output(x) for x in words_for(w)]
    tap = ODD[fastmenu(w).questions[support[0]][1]]
    return replace(w,decks=(tuple(tap if b else ALL^tap for b in col),)+w.decks,
                   prices=(1,)+w.prices)


def confirm(w,q):
    z = prepare(w,q)
    addresses = fastmenu(w).questions
    compiled = circuit(q)
    entries = dict(q["table"])
    receipts = []
    rng = Random(ident([q,vars(w)]))
    for k in range(len(w.roles)):
        row = [acquire(w.decks[i][k],addresses[i][1],rng.getrandbits(128))
               for i in q["support"]]
        x = sum(int(v<0)<<j for j,(v,_) in enumerate(row))
        measured = acquire(z.decks[0][k],addresses[q["support"][0]][1],rng.getrandbits(128))
        check(entries[x]==run_gate(compiled,x)==int(measured[0]<0),"Unrealized table")
        receipts.append((row,measured))
    n = len(receipts)
    return z,dict(inputs=n*len(q["support"]),checks=n,measure=ident(receipts),gate=ident(gate()))
