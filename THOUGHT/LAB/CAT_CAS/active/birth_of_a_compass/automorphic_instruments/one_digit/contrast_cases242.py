"""Test every gap in the learned proof and challenge a tempting stronger cutoff.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh contrast_cases242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer the geometry of packet collisions from a failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from collections import defaultdict
from itertools import combinations
from bound235 import load, pins
from discover242 import waves, mirrors
from forecast241 import C, H, T, B, E, Y, AX, AY
from mera242 import ERR
from peel227 import save, encoded, need, mode, digest
from proof_rivals242 import relation
from read235 import box
from rivals242 import LINKS, P, graph, routes, price
from screen242 import packet_check
from teach242 import infer
from common236 import overlap
from witness236 import vertices

PAIRS = tuple(combinations(range(3),2))
WIDTHS = ERR*C,H*C,B


def cover(values):
    """Keep the three path costs before the max over wave pairs."""
    families = defaultdict(set)
    for profile in infer()["profiles"]:
        for rivals in profile["pairs"]:
            g = graph(rivals,LINKS[0])
            d = tuple(price((routes(g,("wave",i))["wave",j],),WIDTHS) for i,j in PAIRS)
            need(max(d)==price(profile["formula"],WIDTHS),"Profile changed")
            families[relation(LINKS[0],rivals)].add(d)
    costs = {k:max(max(d) for d in rows) for k,rows in families.items()}
    x,retained,stats = waves(costs)
    need(digest(encoded(x))==values["signed_ticks_sha256"] and
         stats["retained"]==values["predictions"]["retained"],"Changed estimate")
    passed = {k:set() for k in families}
    for k,patterns in families.items():
        for t in retained[k]:
            gaps = tuple(C*abs(x[t[i]]-x[t[j]]) for i,j in PAIRS)
            if any(all(a<=b for a,b in zip(gaps,d,strict=True)) for d in patterns):
                passed[k].add(t)
    need(passed["sent"]<=passed["same_order"]<=passed["changed_order"],"Nesting")
    # Compare to Study 241's two-gap characterization only after the search.
    control = set()
    for t in retained["changed_order"]:
        a,b,c = sorted(x[i]*C for i in t)
        if max(b-a,c-b)<=2*(C*(H+ERR)+B) and c-a<=2*(C*(H+ERR)+B+min(C*H,B)):
            control.add(t)
    need(control==passed["same_order"],"Historical two-gap comparison")
    cases = {tuple(r["triple"]) for r in load("mera242.json")["audit"]["counterexamples"]}
    need(cases<=control,"Dropped an adversary")
    for row in values["grades"].values():
        need(set(map(tuple,row["ties"]))<=passed["sent"] and
             set(map(tuple,row["warnings"]))<=passed["changed_order"],"Missed a record")
    return x,retained,dict(templates={k:sorted(rows) for k,rows in families.items()},
                           counts={k:2*mirrors(rows) for k,rows in passed.items()},
                           fixed_order_extra_exclusions=sorted(retained["same_order"]-control))


def swapped(x,t):
    """Counterfactual scalar reports with a reversed association of the pilots.

    Only wave estimates are fixed. All clean values and reports below are
    synthetic. Require exact integer truth slack and rational rival vertices.
    """
    order = sorted(t,key=x.__getitem__)
    w = [x[i] for i in order]
    mid = (w[0]+w[2])//2
    clean = [mid+j*38_000_000_000 for j in (-1,0,1)]
    error = max(abs(a-b) for a,b in zip(clean,w,strict=True))
    if error>ERR:
        return None
    reports = []
    for j,a in zip((-1,0,1),clean,strict=True):
        y = -j*686_600_000_000
        z = (C*a+T//2)//T+y
        reports.append((mid+j*24_000_000_000,y,z,mid+j*25_000_000_000,y))
    xr,yr,z,ax,ay = zip(*reports)
    data = [[box(v,d) for v in values] for values,d in ((ax,AX),(ay,AY),(xr,H),(yr,Y))]
    data.append([[(C,T*(v-E),T*(v+E))] for v in z])
    need(all(len(set(col))==3 for col in (xr,yr,z)),"Repeated rank")
    for i,a in enumerate(clean):
        for value,col in zip((a,yr[i],a,yr[i]),data[:4],strict=True):
            need(col[i][0]<=value<=col[i][1],"Truth outside report")
        need(abs(T*(z[i]-yr[i])-C*a)<=T*E,"Pilot error")
    rivals = ((1,5),(2,5))
    need(relation((0,0),rivals)=="changed_order","Wrong control")
    for p,u in rivals:
        for i,j in enumerate(P[p]):
            rect = overlap(data[2][i],data[0][j]),overlap(data[3][j],data[1][j])
            need(vertices(rect,tuple(data[4][P[u][j]])),"Infeasible swap")
    need(packet_check((0,1,2),data)==(True,False),"Full packet result")
    return dict(order=order,wave=w,span=w[-1]-w[0],clean_x=clean,clean_y=yr,
                max_error=error,reports=reports,rivals=rivals)


def run(write):
    results = load("discover242.json")
    x,retained,summary = cover(results)
    outside = retained["changed_order"]-retained["same_order"]
    witnesses = {}
    for t in sorted(outside):
        example = swapped(x,t)
        if example:
            witnesses[t] = example
    need(witnesses,"No counterexample to the proposed tightening")
    worst = max(witnesses.values(),key=lambda r:r["span"])
    print(summary["counts"],len(outside),"challenged",len(witnesses),"synthetic warnings",
          worst["order"],worst["span"]/T)
    d = dict(inputs=pins("contrast_cases242.py","discover242.json","discover242.py",
                         "rivals242.py","proof_rivals242.py","mera242.json","sample242.json",
                         "ParityWindow.lean","BUY241.md","witness236.py","screen242.py"),
             check=summary,unit=T,challenged=len(outside),mirror_groups=mirrors(witnesses),
             synthetic_only=list(witnesses.values()))
    save("contrast_cases242.json",encoded(d),write)


if __name__=="__main__":
    run(mode())
