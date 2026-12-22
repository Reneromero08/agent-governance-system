"""Grade against odd spatial coefficients with separate orientations and square formulas.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: isolate a second Picard line and test one angular projection on four branches
OFF-FRAME: certified full-level spectrum, supplied Hecke laws, resolved angular coefficients, exact symmetry sector
"""
from pathlib import Path
from hashlib import sha256
import json,sys
from fractions import Fraction
from flint import arb,acb,ctx
def need(ok,msg):
    if not ok:
        raise ValueError(msg)
def get(name):
    return json.loads(Path(name+".json").read_text())
def record(name,x):
    if "--check" in sys.argv:
        need(x==get(name),"drift "+name)
    else:
        with open(name+".json","x") as f:
            f.write(json.dumps(x,separators=(",",":"))+"\n")
ctx.prec,ctx.threads=448,1

Z=10**16
ctx.prec=160
def box(v):
    def ceil(x):
        return int((x*Z).upper().ceil().unique_fmpz())
    return [-ceil(-v),ceil(v)]
def unpack(z):
    return arb(z[0]).union(arb(z[1]))/Z
def rect(v):
    return [box(v.real),box(v.imag)]
def unrect(z):
    return acb(*map(unpack,z))

from math import isqrt
from flint import acb_mat
ctx.prec=200


def reference(path,pair,total):
    raw=get(path)
    bounds={(a,b):arb(l).union(arb(h))/raw["scale"] for a,b,l,h in raw["rows"]}
    def odd(z):
        u,v=int(z.real),int(z.imag)
        for j in range(4):
            if u>v>0:
                return bounds[u,v]
            if v>u>0:
                return -bounds[v,u]
            u,v=-v,u
        return arb(0)
    scale=(2-3*(bounds[4,3]/2)**2-bounds[11,2]).sqrt()
    tag=bounds[3,1]
    w=[arb(t)/total for t in pair]
    primes=[]
    for z in (2+1j,3+2j,4+1j):
        c=odd(z*z)/(2*odd(z))
        primes.append([c+scale*odd(z),c-scale*odd(z)])
    def h(z):
        return odd(z)*scale*(w[0]-w[1])
    def moment(n):
        ans=arb(0)
        for a in range(2,isqrt(n)+1):
            for b in range(1,a):
                if a*a+b*b==n:
                    ans-=8*a*b*(a*a-b*b)*h(complex(a,b))/n**2
        return ans
    lost=[moment(n) for n in (169,221,289)]+[h(10+11j),h(14+5j)]
    return tag,w,primes,lost


def main():
    keys=get("keys")
    total=sum(map(sum,keys))
    lines=[reference(path,pair,total) for path,pair in zip(["../picard_transport/odd","odd"],keys,strict=True)]
    lines.sort(key=lambda r:float(r[0]))
    need(lines[0][0]<lines[1][0],"order")
    truth={"hidden"+str(i):sum(row[3][i] for row in lines) for i in range(5)}
    for k,(tag,w,primes,_) in enumerate(lines):
        truth["tag"+str(k)]=tag
        for j,x in enumerate(w):
            truth["weight"+str(k)+str(j)]=x
            for i,t in enumerate(primes):
                truth["prime"+str(k)+str(j)+str(i)]=t[j]
    p=get("predictions")
    sensor=get("sensor")
    need(not any(m%a==0 for a in (169,221,289) for m in sensor["used"]),"access leak")
    target=arb("0.03")
    scores={}
    for k,t in truth.items():
        point=unpack(p["point"][k])
        whole=unpack(p["propagated"][k])
        scores[k]=dict(truth=box(t),point_error=box(abs(t-point))[1],
                       all_error=box(abs(t-whole))[1],overlap=whole.overlaps(t))
    det=unrect(p["det"])
    # Any matrix perturbation below 1/max row sum of the inverse in induced infinity norm preserves rank.
    q={int(k):unrect(v) for k,v in get("packet").items()}
    H=acb_mat([[q[a*b] for b in [1,9,13,17]] for a in [1,2,5,10]])
    inv=H.inv()
    safe=min(box(1/(4*sum(abs(inv[i,j]) for j in range(4))))[0] for i in range(4))
    need(safe>0 and abs(det)>0 and len(scores)==23,"rank")
    control=abs(unpack(p["naive"])-truth["hidden1"])
    swap=abs(unpack(p["point"]["hidden3"])-truth["hidden4"])
    cap=3*Z//100
    worst=max(v["point_error"] for v in scores.values())
    out=dict(scale=Z,details=scores,central=sum(v["point_error"]<cap for v in scores.values()),
             propagated=sum(v["all_error"]<cap for v in scores.values()),
             overlaps=sum(v["overlap"] for v in scores.values()),worst=worst,rank_margin=safe,
             naive_error=box(control),swap_error=box(swap),det_lower=box(abs(det))[0])
    print({k:v for k,v in out.items() if k!="details"})
    record("results",out)
    need(worst<cap and control>target and swap>target,"forecast or control miss")


if __name__=="__main__":
    main()
