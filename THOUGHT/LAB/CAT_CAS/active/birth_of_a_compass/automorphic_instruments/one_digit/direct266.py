"""Enclose both complex roots of both worlds and verify every common tick.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh direct266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from math import isqrt
from fractions import Fraction as F
from flint import acb,arb
from direct265 import distance,RADIUS,UNIT,TARGET,Frame,ball,E,X,Y,SCALE,Q,validate_point,series
from off266 import SEEDS,GAINS,worlds,control
from grade254 import load,check
from peel227 import save,mode,need,digest,encoded,lock

SRC = tuple("""
PIN266.md direct266.py off266.py off266.json pin266.json pick266.py pick266.json
stress266.json direct265.py grade261.py coherent262.py sites262.py worlds261.py
double261.py grade254.py peel227.py
""".split())


def independent(f,v,gain,ids,ticks):
    d = {p:a*f.u[p] for p,a in v.items()}
    w = {m:y+d.get(m,0) for m,y in f.a.items()}
    # Reconstruct directly from the actual coefficients at z0,
    # including the translated gain. No dependence on the fit.
    from double261 import H
    for j,k in zip(ids,ticks,strict=True):
        z = acb(ball(7-X),ball(j*H-Y))
        t = sum(a*(-f.f[m]*z).exp() for m,a in w.items())
        need(abs(abs(t).log()+ball(gain)-arb(k)/SCALE)<ball(E),"Reading")
    poly = series(w,f.f)
    seed0 = complex((-sum(d.values())/f.a2).sqrt())
    roots = [validate_point(poly,[round(Q*(float(X)+t.real)),round(Q*(float(Y)+t.imag))])
             for t in (seed0,-seed0)]
    base = [int(UNIT*X),int(UNIT*Y)]
    need(all(roots) and distance(*roots)>2*RADIUS and
         all(distance(v,base)+1+RADIUS<UNIT//5 for v in roots),"Pair")
    return roots,[i+j-2*a for i,j,a in zip(*roots,base,strict=True)]


def measure(roots):
    return [a+b for a,b in zip(*roots,strict=True)]


def error(item,total):
    if not item["ok"]:
        return dict(delivered=False,ok=False)
    x,y = [int(item["code"][i:i+40],2)-2**39 for i in (1,41)]
    need([x,y]==item["offset"] and item["code"][0]=="1","Decoder")
    delta = isqrt((total[0]-2*x)**2+(total[1]-2*y)**2)//2+1+RADIUS
    return dict(delivered=True,error=delta,ok=delta<=item["bound"]<=TARGET)


def run():
    t,s,w,p = [load(k+"266.json") for k in ("pin","stress","off","pick")]
    for d in (t,s,p):
        check(d["inputs"])
    need(digest(encoded(w))==s["public"] and w["instrument"]==t["selected"],"Binding")
    i = t["summary"]["case"]
    need(w["columns"][3:]==s["columns"][i] and p["ids"]==t["arms"][i]["ids"],"Placement")
    f = Frame()
    grades,records,random = [],[],[]
    seen = 0
    for col,x in zip(w["columns"],p["answers"],strict=True):
        need(x["key"]==digest(encoded(col)) and x.get("bound",0)<=t["summary"]["upper"]+2,
             "Reader binding")
    for j,(seed,gain) in enumerate(((SEEDS[0],GAINS[0]),(SEEDS[0],GAINS[0]+F(1,2)),
                                   (SEEDS[1],GAINS[1]))):
        roots,total = independent(f,control(f,seed)[0],gain,p["ids"],w["columns"][j])
        random.append(dict(seed=seed,roots=roots,gain=str(gain)))
        grades.append(error(p["answers"][j],total))
    for n,(arm,columns) in enumerate(zip(t["arms"],s["columns"],strict=True)):
        results = []
        for j,(centered,column) in enumerate(zip((False,True),columns,strict=True)):
            refs = []
            for v,g in worlds(f,arm,centered):
                roots,total = independent(f,v,g,arm["ids"],column)
                if n==i:
                    grades.append(error(p["answers"][3+j],total))
                refs.append(roots)
            seen += len(column)
            radius = distance(*[measure(v) for v in refs])//2
            lo,hi = radius-2*RADIUS,radius+2*RADIUS+2
            results.append(dict(roots=refs,lower=lo,upper=hi,violates=lo>TARGET))
        records.append(dict(index=n,sites=len(arm["ids"]),results=results,
                           improves=results[0]["lower"]>results[1]["upper"]))
    a,b = p["answers"][:2]
    same = a["ok"] and b["ok"] and all(a[k]==b[k] for k in ("code","proposal","error"))
    q = records[i]["results"][0]
    delivered = [x["error"] for x in grades if x["delivered"]]
    summary = dict(accepted=sum(x["ok"] for x in p["answers"]),same=same,
                   checked=len(grades),correct=sum(x["ok"] for x in grades),
                   worst=max(delivered,default=None),larger=sum(x["improves"] for x in records),
                   refuted=[x["index"] for x in records if any(z["violates"] for z in x["results"])],
                   lower=q["lower"],upper=t["summary"]["upper"],sites=len(p["ids"]),
                   visits=p["visits"],response_bits=5*81,sensor_bits=63*p["visits"],
                   stress_ticks=seen,stress_only=seen-2*len(p["ids"]),wire=p["bits"])
    need(summary["lower"]<=summary["upper"],"Inconsistent diameter bounds")
    print("Direct",summary,flush=True)
    return dict(summary=summary,grades=grades,records=records,random=random)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("direct266.json",encoded(dict(inputs=src,**run())),write)
