"""Score strict bit predictions and retain every possible reply under bounded error.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify271.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test two frozen sign rules and derive a frequency selection law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: transfer on the archived odd Picard windows only
OFF-FRAME: resolves signs against existing fitted data and bounded wave families
"""
from itertools import product
from grade254 import load
from peel227 import save,mode,encoded,need
from arcs271 import UNIT,SIGMAS


def target(f):
    def sign(box):
        a,b=box
        need(a<=b and a*b>0,"Unknown target")
        return int(a>0)
    return 2*(1-sign(f["mode10"]))+sign(f["mode13"])


def bit(x,y):
    return int(x>0)*2+int(y>0)


def original(span,e,cut):
    # All regions sharing the one raw difference. Boundaries use strict >.
    a,b=span
    a-=2*e
    b+=2*e
    tests=[a<=0 and b>=-cut,a<-cut,b>0 and a<=cut,b>cut]
    return [j for j,t in enumerate(tests) if t]


def phase(spans,e):
    # Both contrasts have the same reference error u. A positive sign
    # needs u > -hi-e, a nonpositive sign needs u <= -lo+e.
    result=[]
    for p,q in product((0,1),repeat=2):
        upper=e
        lower=-e-1
        for (a,b),top in zip(spans,(p,q),strict=True):
            if top:
                lower=max(lower,-b-e)
            else:
                upper=min(upper,-a+e)
        if upper>=-e and upper>lower:
            result.append(2*p+q)
    return result


def evaluate(data,unit,frozen):
    cut=unit*13073//100000
    e=unit*12//1000
    need(unit%100000==0,"Error units")
    def row(box,noise):
        return original(box,noise,cut) if frozen else phase(box,noise)
    def count(noise):
        options=[row(z,noise) for z,_ in data]
        stats={}
        for name,mask in (("10",2),("13",1),("both",3)):
            c=[0,0,0]
            for candidates,(_,t) in zip(options,data,strict=True):
                need(candidates,"Empty reply")
                tags={v&mask for v in candidates}
                c[0 if tags=={t&mask} else 1 if (t&mask) not in tags else 2]+=1
            stats[name]=c
        return stats,options
    clean,groups=count(0)
    paid,allgroups=count(e)
    need(all(set(a)<=set(b) for a,b in zip(groups,allgroups,strict=True)),"Budget")
    def clearance(z,t):
        if frozen:
            a,b=z
            x=(a,b)
            y=(min(abs(a),abs(b))-cut if a*b>0 else -cut,max(abs(a),abs(b))-cut)
        else:
            x,y=z
        return min(x[0] if t&2 else -x[1],y[0] if t&1 else -y[1])
    return dict(nominal=clean,noisy=paid,min_margin=min(clearance(z,t) for z,t in data),
                nominal_codes=groups,noisy_codes=allgroups)


def run():
    d=load("arcs271.json")
    u=load("returns271.json")
    need(u["unit"]==d["unit"]==UNIT,"Grid")
    rows=d["rows"]
    need([r["id"] for r in rows]==[r["id"] for r in u["rows"]]==list(range(4,76)),"Panel")
    result={}
    for k in ("archive","spatial64","spatial8"):
        for first in [True,False]:
            table=[(f[k][0] if first else f[k][1:],target(f)) for f in rows]
            tag=k+("_fixed" if first else "_return")
            result[tag]=evaluate(table,UNIT,first)
    result["late"]=evaluate([(v["d"],target(f)) for v,f in zip(u["rows"],rows,strict=True)],UNIT,False)
    for s in SIGMAS[1:]:
        data=[(f["profile"][str(s)],target(f)) for f in rows]
        result[str(s)]=evaluate(data,d["profile_unit"],False)
    bins=[[0]*4 for _ in range(4)]
    for group,f in zip(result["archive_fixed"]["nominal_codes"],rows,strict=True):
        need(len(group)==1,"Original comparison unresolved")
        bins[group[0]][target(f)]+=1
    optimum=sum(max(z) for z in bins)
    need(optimum==max(sum(bins[j][t] for j,t in enumerate(mapping))
                      for mapping in product(range(4),repeat=4)),"Relabeling check")
    return dict(unit=UNIT,profile_unit=d["profile_unit"],bins=bins,best=optimum,scores=result)


if __name__=="__main__":
    result=run()
    print(result["bins"],result["best"])
    for k,v in result["scores"].items():
        print(k,v["nominal"]["both"],v["noisy"]["both"],v["min_margin"])
    save("grade271.json",encoded(result),mode())
