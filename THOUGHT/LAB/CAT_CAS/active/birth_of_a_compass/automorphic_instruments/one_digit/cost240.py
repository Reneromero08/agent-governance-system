"""Bound both recorder alphabets with cliques of confusable rank words.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cost240.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict hidden link failures from a separate wave representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast ambiguity in shuffled split-prime measurements
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from itertools import combinations
from fractions import Fraction as Q

from graph239 import report
from binding239 import xmap,parity
from certificate239 import FOUR
from colour238 import CODE
from bound235 import load,pins
from read239 import P
from peel227 import mode,save,encoded,need

SRC = ("cost240.py","graph239.py","match240.json","extend240.json","binding239.py",
       "read239.py","certificate239.py","match240.py","peel227.py","colour238.py")


def group(r):
    # For each rival pair with identical opposite recorder input we
    # require distinct messages even from a two-permutation encoder.
    tables = [{},{}]
    for p,words in r["links"]:
        for u in words:
            a = tuple(xmap(p,v) for v in u)
            b = tuple(u)
            for j,(left,right) in enumerate(((a,b),(b,a))):
                d = tables[j].setdefault(right,{})
                need(d.setdefault(left,p)==p,"Full words lost a link")
    return tables


def add(edges,table,n):
    for other,d in table.items():
        for a,b in combinations(sorted(d),2):
            need(d[a]!=d[b],"Non-rival")
            def number(w):
                return 6*w[0]+w[1] if len(w)>1 else w[0]
            edges.setdefault((number(a),number(b)),[n,other,d[a],d[b]])


def cost(data):
    n = 6 if data["arm"]=="single" else 36
    tables = [{},{}]
    for k,r in data["ambiguous"].items():
        for graph,table in zip(tables,group(r),strict=True):
            add(graph,table,int(k))
    out = {}
    for name,graph in zip(("x","y"),tables,strict=True):
        cert = report(set(graph),n)
        need(not cert["loops"],"Word collision")
        clique = cert["clique"]
        out[name] = dict(size=len(clique),clique=clique,edges=len(graph),chi=cert["chi"],
                        witnesses=[[e,graph[e]] for e in combinations(clique,2)])
    # A coloring on each side alone is insufficient. The joint rule
    # must distinguish ALL rivals. Replay first-permutation codes.
    def works(rule):
        for r in data["ambiguous"].values():
            bins = {}
            for p,z in r["links"]:
                for w in z:
                    u = w[0]
                    pack = (rule[xmap(p,u)],u)
                    if bins.setdefault(pack,p)!=p:
                        return False
        return True
    # Post hoc relocation of the original y code to x.
    choices = [tuple(parity(i) for i in range(6)),CODE,FOUR,tuple(range(6))]
    good = [works(c) for c in choices]
    out["relocated"] = good[1]
    need([good[j] for j in (0,2,3)]==[data["scores"][k][0]==data["n"]
                                      for k in ("split","four","joint")],
         "Joint check")
    out["upper"] = [len(set(choices[good.index(True)])),6]
    out["lower"] = [out[j]["size"] for j in ("x","y")]
    need(all(a<=b for a,b in zip(out["lower"],out["upper"],strict=True)),"Cost")
    return out


def bottleneck(c,other,tagged):
    y = (1,2,0)
    a = [v+c*j for j,v in enumerate(y)]
    b = [v+c*j for j,v in enumerate(other)]
    return min(max(abs(a[j]-b[p[j]]) for j in range(3)) for p in P
               if not tagged or all(y[j]==other[p[j]] for j in range(3)))/2


def hexagon(c):
    a = (2,0,1)
    swaps = [(2,1,0),(0,2,1),(1,0,2)]
    d,b = [bottleneck(c,a,t) for t in (False,True)]
    s,f = [min(bottleneck(c,v,t) for v in swaps) for t in (False,True)]
    need((d,b,s,f)==(min(abs(c),abs(c-1),1),abs(c),min(abs(c),1)/2,abs(c)/2),"Hexagon")
    return list(map(str,(c,d,b,s,f)))


def run(write):
    records = load("match240.json")["records"]
    records.update({"mix_"+k:r for k,r in load("extend240.json")["records"].items()})
    bounds = {}
    for k,d in records.items():
        stats = cost(d)
        print(k,stats["lower"],stats["upper"],flush=True)
        bounds[k] = stats
    tests = [hexagon(Q(j,100)) for j in range(-200,301)]
    save("cost240.json",encoded(dict(inputs=pins(*SRC),bounds=bounds,hexagon=tests)),write)


if __name__=="__main__":
    run(mode())
