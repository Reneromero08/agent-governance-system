"""Post-recovery comparison with all withheld spatial boxes.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the prime square without a local recurrence in the spatial reconstruction
OFF-FRAME: inherited occupied Picard windows, growth, parity and full level inversion
"""
from input import *
def audit():
    scores=[]
    for i in range(7):
        ref=charts(i)
        for n in masks:
            keep=loadmask(n,i)
            v=get(f"free{i}_{n}")
            counts=[]
            for o,d in enumerate(ref):
                g={(x,y):unpack([a,b]) for x,y,a,b in v[o]}
                need(not set(g)&set(keep[o]) and set(g)|set(keep[o])==set(d),"partition")
                need(all(d[k].overlaps(x) for k,x in g.items()),"erased coordinate")
                counts.append([len(g),sum(abs(x-d[k])<arb(3)/100 for k,x in g.items())])
            scores.append([i,n,counts])
    data=get("validation")
    need(len(data)==32 and len({(r["center"],*r["p"]) for r in data})==32,"panel")
    need(all(r["agrees"] and r["shift_rejected"] and r["restored"] for r in data),"test")
    even=[r for r in data if r["even_rejected"]]
    need(all((norm(r["p"]) in (5,13,17))==r["even_rejected"] for r in data),"split")
    return dict(overlaps=sum(k for i,n,d in scores for k,v in d),
                sharp=sum(v for i,n,d in scores for k,v in d),scores=scores,
                oriented=len(data),accurate=sum(r["sharp"] for r in data),
                smallest_split=min(r["even"][0] for r in even),
                largest_split=max(r["even"][1] for r in even))
if __name__=="__main__":
    a=audit()
    print({k:v for k,v in a.items() if k!="scores"})
    record("audit",a)
