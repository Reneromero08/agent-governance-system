"""Rebuild equivalences from masks and check an analytical witness for the collapse.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit290.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test common labels with an independently calibrated spatial reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: seed-only numerical cosine waves and synthetic digitization
"""
from collections import defaultdict, Counter
from fractions import Fraction as F
from itertools import combinations,product
from pathlib import Path
import json

from design282 import check,pin,save
from audit289 import unpack


def load(name):
    return json.loads(Path(name+".json").read_bytes())


def direct(a,b):
    # Rational endpoints from the rounded sensor files, independent of decode.
    bounds = []
    for x,y in zip(a,b,strict=True):
        bounds.append([F(99*l+h,10**14) for l,h in zip(x["box"],y["box"],strict=True)])
    out = []
    for n,(i,j) in enumerate([(0,0),(1,1),(2,2),*combinations(range(3),2)]):
        raw = [(u+v+int(i==j))/2 for u,v in zip(*bounds[3+2*n:5+2*n])]
        x = [u*v for u,v in product(bounds[i],bounds[j])]
        if i==j and min(bounds[i])<=0<=max(bounds[i]):
            x.append(F(0))
        out.append([min(raw)-max(x),max(raw)-min(x)])
    return out


def distances(keys,old,new,tag):
    # Floyd-Warshall within public contexts. Fresh reports use separate
    # letters only when the decoder is told which instrument supplied them.
    groups = defaultdict(list)
    for i,key in enumerate(keys):
        groups[tuple(key)].append(i)
    supports = [s|{m+tag} for s,m in zip(old,new,strict=True)]
    D = {}
    for group in groups.values():
        for i,j in product(group,repeat=2):
            D[i,j] = 0 if i==j else 1 if supports[i]&supports[j] else 999
        for k in group:
            for i,j in product(group,repeat=2):
                D[i,j] = min(D[i,j],D[i,k]+D[k,j])
    return D


def run():
    data = load("transfer290")
    rows = load("spatial290")["rows"]
    check(all(pin(f)==h for f,h in data["inputs"].items()),"data drift")
    for row in rows:
        for c in row["channels"]:
            check(c["box"][0]<=c["analog"]<=c["box"][1] and
                  abs(c["analog"]-c["digit"])<=c["fee"]+1 and c["drift"]<=10**5,"sensor")
    failed = set()
    groups = []
    for p,old in zip(data["panels"],load("cross289")["panels"],strict=True):
        keys,pairs = old["public"],old["pairs"]
        base = [set() for _ in pairs]
        for v in old["views"].values():
            for s,letters in zip(base,unpack(v,len(pairs),722),strict=True):
                s.update(letters)
        for i,(a,b) in enumerate(pairs):
            d = direct(rows[a]["channels"],rows[b]["channels"])
            check([[v*data["denominator"] for v in edge] for edge in d]==p["entries"][i],"rational")
            check(sum(2**j for j,(l,h) in enumerate(d) if l*h>0)==p["new"][i],"report")
        for tag,name in ((0,"pooled"),(64,"tagged")):
            D = distances(keys,base,p["new"],tag)
            check(all((dist!=999)==(p[name+"_labels"][i]==p[name+"_labels"][j])
                      for (i,j),dist in D.items()),"closure")
            for t in p["obligations"]:
                i,j = (pairs.index(t[k]) for k in ("first","second"))
                check(t[name]==(D[i,j]==999),"pair")
                if not t[name]:
                    failed.add(tuple(keys[i]))
                    path = t[name+"_path"]
                    check(len(path)==D[i,j] and path[0][0]==pairs[i] and path[-1][1]==pairs[j],"length")
                    at = i
                    for a,b,m,x,y in path:
                        check(a==pairs[at] and (not tag or x==y),"chain")
                        for pair,side in ((a,x),(b,y)):
                            at = pairs.index(pair)
                            check(keys[at]==keys[i] and
                                  m in (base[at] if side=="old" else {p["new"][at]}),"edge")
        groups.extend(dict(key=k,pair=pair,old=sorted(s),new=m,lo5_minus_hi17=u[0][0]-u[2][1],
                           hi5_minus_lo17=u[0][1]-u[2][0])
                      for k,pair,s,m,u in zip(keys,pairs,base,p["new"],p["entries"],strict=True))
    local = [r for r in groups if tuple(r["key"]) in failed]
    check([r["pair"] for r in local]==[[47,67],[47,71],[47,73]],"local scope")
    # Post-hoc local lemma, no changes to instrument, choices or scores.
    # Old words get a zero suffix. The new channel can compare two intervals.
    words = []
    for r in local:
        check(r["lo5_minus_hi17"]>0 or r["hi5_minus_lo17"]<0,"strict order")
        bit = int(r["lo5_minus_hi17"]>0)
        words.append({(m,0) for m in r["old"]}|{(r["new"],bit)})
    check(all(u.isdisjoint(v) for u,v in combinations(words,2)),"order witness")
    check(len(set(r["new"] for r in local))<len(local),"need extra information")
    print(local)
    save("audit290.json",dict(pinned=pin("transfer290.json"),local=local,
                              denominator=data["denominator"],checked=sum(
                              len(p["obligations"]) for p in data["panels"])))


if __name__=="__main__":
    run()
