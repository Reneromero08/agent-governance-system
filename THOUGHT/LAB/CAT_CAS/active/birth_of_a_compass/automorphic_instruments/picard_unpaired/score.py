"""Independent raw spatial targets, negative pairs and fixed-script controls.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection partners and angular geometry without supplied pairings
OFF-FRAME: full Gaussian level, known norm dictionary, normalized Hecke laws, finite mixtures
"""
from codec import *

from emit import build,aggregate
from answer import infer
used,trace,shell=build(forbidden)
def high(z):
    return float(abs(z).upper())
def cert(z):
    return bool(abs(z)<arb(3)/100)
def grade(key,q,f):
    a,w,n=key
    k=q["k"]
    control=[]
    for p in choices:
        ref=rect(aggregate(key,shell,p*p))
        control.append(angles[infer(q,ref,p)]==n)
    m=choices.index(q["ask"])
    other=aggregate(key,shell,choices[1-m]**2)
    error=other-acb(*f["other"])
    r=dict(actual=len(a),estimate=k,lower=k if q["minor"]["certified"] else 0,
           correct=f["n"]==n,ask=q["ask"],fixed=control,margins=q["margins"],
           imag_spread=max(max(t[1] for t in s)-min(t[1] for t in s) for s in q["squares"]),
           square_error=high(error),square=cert(error))
    if k!=len(a):
        return r
    def dist(perm):
        return sum(abs(complex(*q["sig"][i][t])-complex(shell(a[j],n,p)))**2
                   for i,j in enumerate(perm) for t,p in enumerate(bases))
    perm=min(it.permutations(range(k)),key=dist)
    ids=[a[j] for j in perm]
    real={(i,j) for i,j in it.combinations(range(k),2) if ids[i]//2==ids[j]//2}
    proposed={(i,j) for i,j,v in q["maps"] if v["accept"]}
    forced=set()
    for i,j,v in sorted(q["maps"],key=lambda t:t[2]["test"]):
        if all(i not in e and j not in e for e in forced):
            forced.add((i,j))
    wt=max(abs(q["weights"][i]-w[j]/sum(w)) for i,j in enumerate(perm))
    maperr=[]
    transfer=[]
    for i,j,v in q["maps"]:
        if not v["accept"]:
            continue
        (u,l),(t,h)=v["F"]
        maperr.append(max(abs(u-1),abs(l),abs(t),abs(h+1)))
        for p in (65,85,221):
            x=shell(ids[i],n,p)
            transfer.append(acb(u,l)*x.real+acb(t,h)*x.imag-shell(ids[j],n,p))
    errors=[]
    for j,pred in zip(ids,f["spatial"]):
        refs=[trace(j,x*y) for s,t in edges for x in [bases[s],bases[s].conjugate()]
              for y in [bases[t],bases[t].conjugate()]]
        errors.extend(v-c for v,c in zip(refs,pred,strict=True))
    r.update(worst_weight=wt,pairs=len(real),neg=k*(k-1)//2-len(real),tp=len(proposed&real),
             fp=len(proposed-real),forced_fp=len(forced-real),forced_fn=len(real-forced),
             relation=max(maperr,default=0),checks=len(transfer),passed=sum(map(cert,transfer)),
             map_error=max(map(high,transfer),default=0),total=len(errors),bounded=sum(map(cert,errors)),
             central=sum(abs(float(x.mid()))<.03 for x in errors),mode_error=max(map(high,errors)))
    r["complete"]=bool(r["correct"] and r["lower"]==k and wt<.03 and proposed==real and
                       r["square"] and all(map(cert,errors)) and all(map(cert,transfer)))
    return r

rows=list(map(grade,get("keys"),get("requests"),get("forecasts")))
need(len(rows)==35,"coverage")
total={k:sum(t.get(k,0) for t in rows) for k in
       ["correct","square","pairs","neg","tp","fp","forced_fp","forced_fn","checks","passed",
        "total","bounded","central","complete"]}
peak={k:max(t.get(k,0) for t in rows) for k in
       ["imag_spread","square_error","worst_weight","relation","map_error","mode_error"]}
C=[[r["margins"][i] for r in rows] for i in range(2)]+[[max(r["margins"]) for r in rows]]
control=dict(fixed=[sum(t["fixed"][i] for t in rows) for i in range(2)],
             chosen=[sum(t["ask"]==p for t in rows) for p in choices],
             min_margin=list(map(min,C)),above=[sum(x>.03 for x in row) for row in C],
             only=[sum(x>.03>=y for x,y in zip(C[i],C[1-i])) for i in range(2)],
             floors=sum(t["actual"]==t["lower"] for t in rows))
record("scores",dict(total=total,peak=peak,control=control,rows=rows))
print(total,peak,control)
