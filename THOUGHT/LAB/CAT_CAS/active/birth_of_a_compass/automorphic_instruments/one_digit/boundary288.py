"""Compute conditional information and certify the orientation ambiguity bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh boundary288.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict conditional rival partitions for measurement choice
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: active interval readout on synthetic mixtures
"""
from collections import Counter
from itertools import product, combinations
from math import log2, fsum
from pathlib import Path
import json

from design282 import check, save, pin


def entropy(labels):
    counts = Counter(labels)
    n = sum(counts.values())
    return fsum(-c/n*log2(c/n) for c in sorted(counts.values()))


def exchange(primary,signs,transcripts):
    # Reusable for any two finite observations on the same list of worlds.
    n = len(signs)
    check(n==len(primary)==len(transcripts),"paired")
    h0 = entropy(primary)
    hs = entropy(zip(primary,signs))-h0
    ht = entropy(zip(primary,transcripts))-h0
    joint = entropy(zip(primary,signs,transcripts))-h0
    return dict(sign=hs,transcript=ht,gained=joint-hs,lost=joint-ht,net=ht-hs)


EDGES = ((0,1),(0,2),(1,2))


def components(graph):
    blocks = [{i} for i in range(3)]
    for (i,j),u in zip(EDGES,graph,strict=True):
        if u:
            connected = [b for b in blocks if i in b or j in b]
            blocks = [b for b in blocks if b not in connected]+[set.union(*connected)]
    return len(blocks)


def orientations():
    # Fix the first sign. Each row is a global-flip orbit.
    return {tuple(x[i]*x[j] for i,j in EDGES) for t in product((-1,1),repeat=2)
            for x in [(1,*t)]}


def run():
    seal = json.loads(Path("sealed288.json").read_bytes())
    report = json.loads(Path("events288.json").read_bytes())
    check(report["seal"]==pin("sealed288.json"),"wrong table")
    codes = orientations()
    check(len(codes)==4,"global flip")
    for mask in product((0,1),repeat=3):
        freq = Counter(tuple(u*m for u,m in zip(row,mask)) for row in codes)
        check(set(freq.values())=={2**(components(mask)-1)},"component law")
    output = {}
    for key,sl in zip(sorted(report["panels"]),[slice(0,162),slice(162,362)],strict=True):
        primary = [a for a,b in seal["pairs"][sl]]
        s = list(map(tuple,seal["predictions"]["sign"][sl]))
        t = list(map(tuple,report["replies"][sl]))
        m = [tuple(int(u!=0) for u in row) for row in t]
        counts = Counter()
        for a,b,c in zip(s,t,m,strict=True):
            check(a[:3]==(1,1,1) and a[3:] in codes,"ideal geometry")
            check(tuple(x*y for x,y in zip(a,c))==b,"mask factorization")
            counts[components(b[3:])] += 1
        loss = Counter()
        for i,j in combinations(range(len(t)),2):
            if primary[i]==primary[j] and t[i]==t[j] and s[i]!=s[j]:
                loss[components(t[i][3:])] += 1
        check(loss[1]==0 and sum(loss.values())==report["panels"][key]["masks"]["lost"],"loss")
        info = exchange(primary,s,t)
        cap = sum((c-1)*n for c,n in counts.items())/len(t)
        check(info["lost"]<=cap+1e-12,"orientation bound")
        check(abs(info["gained"]-exchange(primary,s,m)["gained"])<1e-12,"mask information")
        info.update(loss_cap=cap,graph_components=counts,lost_pairs_by_components=loss)
        output[key] = info
        print(key,info)
    save("boundary288.json",output)


if __name__=="__main__":
    run()
