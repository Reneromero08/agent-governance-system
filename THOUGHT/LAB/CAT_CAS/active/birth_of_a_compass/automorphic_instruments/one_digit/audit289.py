"""Independent rational replay and common labels when even the view is hidden.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit289.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate signal and precision effects on uncertainty masks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: crossed counterfactual precision profiles on the archived readouts
"""
from base64 import b64decode
from collections import Counter
from itertools import combinations
from math import fsum,log2
from pathlib import Path
import json
import zlib

from design282 import check, save, pin
from verify280 import panel
from verify287 import independent


def endpoints(source,pair):
    result = []
    for k in range(6):
        lo,hi = independent(source,pair,k)
        check(lo.denominator==hi.denominator==1,"integer lattice")
        result.append((abs(int(lo+hi)),int(hi-lo)))
    return list(zip(*result))


def relation(keys,rows):
    support = list(map(set,rows))
    # Graph search, independently of the component-merging implementation.
    unseen = set(range(len(rows)))
    labels = [-1]*len(rows)
    while unseen:
        seed = min(unseen)
        stack = [seed]
        unseen.remove(seed)
        while stack:
            i = stack.pop()
            labels[i] = seed
            children = {j for j in unseen if keys[i]==keys[j] and support[i]&support[j]}
            stack.extend(children)
            unseen -= children
    return support,labels


def conditional(keys,rows):
    # Recompute conditional mutual information directly from count ratios.
    def mi(labels):
        g = Counter()
        y = Counter()
        l = Counter()
        joint = Counter()
        for key,row in zip(keys,labels):
            g[key] += len(row)
            for value,n in Counter(row).items():
                y[key,value] += n
        for key,values,count in grouped:
            for c in range(cols):
                for v,n in Counter(r[c] for r in values).items():
                    l[key,c] = count
                    joint[key,c,v] = n
        return fsum(n*log2(n*g[k]/(l[k,c]*y[k,v]))
                    for (k,c,v),n in joint.items())/total
    cols = len(rows[0])
    total = len(rows)*cols
    grouped = []
    for k in sorted(set(keys)):
        sub = [r for u,r in zip(keys,rows) if u==k]
        grouped.append((k,sub,len(sub)))
    reader = mi(rows)
    parts = []
    for k,values,count in grouped:
        sums = Counter(v for r in values for v in r)
        for r in values:
            parts.extend(n*log2(n*count/sums[v]) for v,n in Counter(r).items())
    return fsum(parts)/total,reader


def unpack(view,n,d):
    raw = zlib.decompress(b64decode(view["masks"]))
    check(len(raw)==n*d and max(raw)<64,"mask tape")
    return [raw[t:t+d] for t in range(0,len(raw),d)]


def review(source,p,profiles):
    pairs = p["pairs"]
    n,d = len(pairs),len(profiles)
    keys = list(map(tuple,p["public"]))
    views = {k:unpack(v,n,d) for k,v in p["views"].items()}
    for k,rows in views.items():
        info = p["views"][k]["summary"]["info"]
        x,r = conditional(keys,rows)
        check(abs(x-info["wave"])+abs(r-info["reader"])<1e-10,"independent information")
        check(relation(keys,rows)[1]==p["views"][k]["components"],"components")
    centers = [endpoints(source,pair)[0] for pair in pairs]
    for row,c in zip(views["residual"],centers,strict=True):
        check(all(m==sum(2**k for k in range(6) if c[k]>rad[k])
                  for m,rad in zip(row,profiles,strict=True)),"donor replay")
    mixture = [b"".join(rows[i] for rows in views.values()) for i in range(n)]
    support,labels = relation(keys,mixture)
    code_counts = Counter(labels)
    group_counts = Counter(keys)
    shared_bits = fsum(log2(group_counts[k]/code_counts[l]) for k,l in zip(keys,labels))/n
    old = [(i,j) for i,j in combinations(range(n),2) if keys[i]==keys[j]
           and p["original"][i]!=p["original"][j]]
    levels = []
    for i,j in old:
        passed = [all(u!=v for u,v in zip(rows[i],rows[j])) for rows in views.values()]
        all_hidden = not support[i]&support[j]
        coherent = labels[i]!=labels[j]
        check(not coherent or all_hidden,"label witness")
        # One bit differs for all profiles and all views, no knowledge of either.
        bit = next((k for k in range(6)
                    if {u>>k&1 for u in support[i]}.isdisjoint(v>>k&1 for v in support[j])),None)
        levels.append([i,j,all(passed),all_hidden,coherent,bit])
    first = next(((pairs[i],pairs[j],k) for i,j,_,_,_,k in levels if k is not None),None)
    summary = dict(old=len(old),all_views_common=sum(w[2] for w in levels),
                   hidden_both=sum(w[3] for w in levels),global_label=sum(w[4] for w in levels),
                   single_bit=sum(w[5] is not None for w in levels),common_bits=shared_bits,
                   gas_angular=sum(u!=v for r,s in zip(views["gas"],views["angular"])
                                   for u,v in zip(r,s)),example=first)
    print(summary)
    return dict(summary=summary,labels=labels,distinctions=levels)


def run():
    t = json.loads(Path("cross289.json").read_bytes())
    source = panel()
    profiles = [endpoints(source,pair)[1] for pair in t["profiles"]]
    save("audit289.json",dict(source=pin("cross289.json"),
                             panels=[review(source,p,profiles) for p in t["panels"]]))


if __name__=="__main__":
    run()
