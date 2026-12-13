"""Independently reconstruct the emitted partitions and the compatible global parity space.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct intermediate questions and preserve alternative continuations on unseen inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import defaultdict
from itertools import combinations

from reader_bank import check,ident,previous
from new_panels import encode,raw_pair


def words(w):
    # Positive character decks have bit zero clear. Their complements
    # have bit zero set. No dependency on the searcher's fast menu.
    return [sum((1-(d&1))<<i for i,d in enumerate(row)) for row in zip(*w.decks,strict=True)]


def reconstruct(w,p):
    xs = words(w)
    if p["kind"]=="defer":
        return None
    if p["kind"]=="append":
        q = p["question"]
        known = dict(q["table"])
        keys = [sum(((x>>i)&1)<<j for j,i in enumerate(q["support"])) for x in xs]
        if set(keys)-set(known):
            return None
        if len({known[k] for k in keys})<2:
            return None
        return [(x<<1)+known[k] for x,k in zip(xs,keys,strict=True)]
    interim = p.get("bank",[1<<i for i in range(10)])
    columns = [[(x&mask).bit_count()%2 for x in xs] for mask in interim]
    if any(len(set(v))<2 for v in columns):
        return None
    built = []
    for ix,a,b in p["action"]:
        op,t,wires = previous()[0]["primitives"][ix]
        if op==0:
            result = columns[a]
        elif op==1:
            result = [int(x!=y) for x,y in zip(columns[a],columns[b],strict=True)]
        else:
            result = []
            for pair in zip(columns[a],columns[b],strict=True):
                i,j,k = [pair[d] for d in wires]
                result.append((t>>(i+2*j+4*k))%2)
        if len(set(result))<2:
            return None
        built.append(result)
    return [x+2*y+4*z for x,y,z in zip(*built,strict=True)]


def public_check(w,table):
    xs = words(w)
    indices,contexts = defaultdict(list),defaultdict(list)
    for i,label in enumerate(w.roles):
        indices[label].append(i)
        contexts[label[0]].append(i)
    check(sorted(row[0] for row in table)==list(range(1,1024)),"Missing parity")
    compatible = [0]
    for mask,key,facts in table:
        bits = [sum(x>>j&1 for j in range(10) if mask>>j&1)%2 for x in xs]
        exact = all(len({bits[i] for i in cell})==1 for cell in indices.values())
        if exact:
            compatible.append(mask)
        balanced = all(2*sum(bits[i] for i in c)==len(c) for c in contexts.values())
        check(key==sum(int(b!=bits[0])<<i for i,b in enumerate(bits)) and
              facts==2*int(2*sum(bits)==len(bits))+8*int(balanced)+64*int(exact),
              "Stored projection mismatch")
    check(all(a^b in compatible for a in compatible for b in compatible),"Open parity space")
    return compatible


def audit(seed,kind,w,panels,row):
    masks,_ = encode(seed,kind)
    public = set(words(w))
    check(len(public)==64,"Repeated public input")
    for z in panels:
        x = words(z)
        check(not public.intersection(x) and len(x)==len(set(x)),"Calibration leak")
    x,y = panels
    if kind==4:
        check(x.decks==y.decks and len(x.roles)==len(y.roles),"Changed twin")
        cells = defaultdict(set)
        for (g,a),(h,b) in zip(x.roles,y.roles,strict=True):
            check(h==g and a!=b,"Invalid ordered pair")
            cells[g].add((a,b))
        check(all(len(s)==12 for s in cells.values()),"No joint obstruction")
    else:
        check(set(words(x)).isdisjoint(words(y)),"Repeated hidden word")
    # Reconstruct functional relations up to the unknown permutation
    # of four answer names in each context.
    for part,z in enumerate((w,x,y)):
        rx = words(z)
        for ab in ([0,2] if kind==4 and not part else [2 if kind==4 and part==2 else 0]):
            canonical = {}
            for v,(g,a) in zip(rx,z.roles,strict=True):
                code = tuple((v&m).bit_count()%2 for m in masks[ab:ab+2])
                check(canonical.setdefault((g,a),code)==code,"Secret cell drift")
            check(all(len({val for (g,y),val in canonical.items() if g==h})==4
                      for h in set(g for g,a in z.roles)),"Bad code")
    linear = public_check(w,row["products"])
    check(set(masks).issubset(linear),"True continuation absent")
    return dict(space=linear,raw=[raw_pair(z) for z in (w,x,y)],masks=masks,
                words=[ident(words(z)) for z in (w,x,y)])
