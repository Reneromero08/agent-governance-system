"""Retrospective augmentation of the immutable bank. Charge every new site.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify275.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize a robust measurement code from the unresolved records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: changed mixing of the same spatial inputs under bounded error
"""
import numpy as np
from itertools import combinations
from grade275 import (T, E, S, ETA, response, read, add, interval, gap, tally, ctx,
                      need, mode, save, encoded)


def weak_edges(data,bank):
    raw = data["single"]
    singles = [response(s,bank) for s in raw]
    edges = []
    for i,j,_ in read("grade")["transfer"]["failures"]:
        m = add(raw[i],raw[j])
        out = response(m,bank)
        for k,s in enumerate(singles):
            votes = [i for i,(x,y) in enumerate(zip(out,s,strict=True)) if gap(x,y)>0]
            if len(votes)>=3:
                continue
            # Even with zero upstream noise, these pairs agree within
            # the two ordinary log budgets on all but the marked cells.
            exact = zip(response(m,bank,2),response(raw[k],bank,2),strict=True)
            bounds = [max(x[1]-y[0],y[1]-x[0]) for x,y in exact]
            need([j for j,b in enumerate(bounds) if b>=2*E]==votes, "nominal ambiguity")
            edges.append(dict(pair=[i,j],single=k,distinct=votes,upper=bounds))
    return edges


def run():
    ctx.prec,ctx.threads = 192,1
    data,bank = read("taps"),read("design")["pairs"]
    edges = weak_edges(data,bank)
    raw = data["single"]
    n = len(raw)
    remaining = set(range(80))-set(sum(bank,[]))
    words = np.asarray(raw,dtype=float)/float(S)
    a,b = np.asarray(list(combinations(range(n),2))).T
    worlds = np.vstack((words,words[a]+words[b])).T.copy()
    residual = [(add(raw[i],raw[j]),raw[e["single"]]) for e in edges for i,j in [e["pair"]]]
    # Seek two unused pairs that each distinguish EVERY weak edge.
    # The floating screen only shortlists. Certify the full bank below.
    scores = []
    for i,j in combinations(sorted(remaining),2):
        u,v = worlds[i],worlds[j]
        if np.min(np.minimum(abs(u+v),abs(u-v)))<=4.02e-6:
            continue
        values = []
        for m,p in residual:
            x,y = [interval(s[i],s[j],ETA+2) for s in (m,p)]
            if not x or not y or gap(x,y)<=0:
                break
            values.append(gap(x,y))
        if len(values)==len(edges):
            scores.append((min(values),i,j))
    options = sorted(scores,reverse=True)
    # Take the top candidate, then its strongest disjoint partner.
    best = next(((a,b) for idx,a in enumerate(options) for b in options[idx+1:]
                 if not set(a[1:]).intersection(b[1:])),None)
    need(best is not None,"no disjoint repair")
    patch = [[i,j] for _,i,j in best]
    full = bank+patch
    need(len(set(sum(full,[])))==2*len(full),"collision")
    stats = tally(data,full)
    print(len(edges), "weak edges",len(options),"universal repairs",patch,
          [data["taps"][i] for i in sum(patch,[])])
    for k in ("old","transfer"):
        print(k,stats[k]["counts"],stats[k]["weakest"])
    return dict(post_grade=True,edges=edges,minimum_additions=3-min(len(r["distinct"]) for r in edges),
                both_split=len(options),patch=patch,
                addresses=[[data["taps"][i],data["taps"][j]] for i,j in patch],
                min_new_gaps=[s for s,i,j in best],ticks=T,**stats)


if __name__=="__main__":
    create = mode()
    save("extend275.json",encoded(run()),create)
