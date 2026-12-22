"""Reverse angular forecast, local Euler product and a missing edge test.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reverse286.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover shared Hecke data across gas, space and complex angles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: conditional arithmetic readout and finite angular transforms
"""
from cmath import exp
from itertools import product
from math import log,atan2,sin,sqrt
from statistics import median

from verify286 import sources,load,check,pin,save
from predict286 import P,N,ANG,M,norm,weight
from verify280 import times,ratio,line,sign,mul,Q

TIMES = (0,7,31,127)
A = P[0]


def radial(n,s):
    return exp(-.5*s*log(n/5))


def supported(n):
    for p in N:
        while n%p==0:
            n //= p
    return n==1


def series(w,k,s,local=False):
    return sum(float(v)*weight(k,z)*radial(norm(z),s) for z,v in zip(M,w,strict=True)
               if not local or supported(norm(z)))


def product_value(v,k,s):
    # A plus angular convention matches the real sine series after normalization.
    def branch(r):
        value = 1
        for p,u,d in zip(P,v["mu"],v["d"],strict=True):
            for j in (1,-1):
                x = exp(-.5*s*log(norm(p))+1j*j*k*atan2(p.imag,p.real))
                value /= 1-(u+r*j*d)*x+x*x
        return value
    return (branch(1)-branch(-1))/(4j*v["d"][0]*sin(k*atan2(1,2))*exp(-.5*s*log(5)))


def reach(ev,k,s):
    # Ratio bound from the anchor difference, without odd fit coefficients.
    h = line(ev)[A]
    check(sign(h[A])>0,"reference")
    center,width = 0j,0.
    for z,box in h.items():
        l,u = ratio(box,h[A]) if z!=A else (1,1)
        t = weight(k,z)*radial(norm(z),s)
        center += t*float((l+u)/2)
        width += abs(t)*float((u-l)/2)
    return center,width


def infinite_tail(k,R):
    # At norm n, |W|<=R sqrt(n)/2. At most sqrt(n) directions per n.
    explicit = sum((x*x+y*y)**(-4.5) for x in range(2,33) for y in range(1,x)
                   if 125<x*x+y*y<=1024)
    return 5**5*R/(2*abs(sin(k*atan2(1,2))))*(explicit+1/(3*1024**3))


def triangle(ev):
    # Obtain the missing bc sign and magnitude from ab, ac and aa only.
    h = line(ev)
    a,b,c = P
    cross = [h[a][x] for x in (b,c)]
    uv = mul(Q(1,2),ratio(times(*cross),h[a][a]))
    actual = mul(Q(1,2),h[b][c])
    return dict(agree=sign(uv)==sign(actual)!=0,overlap=max(uv[0],actual[0])<=min(uv[1],actual[1]),
                predicted=list(map(str,uv)),actual=list(map(str,actual)))


def run():
    f,bank,odd = sources()
    limits = [x["ratio"] for n in [270,271] for x in load("field%d.json"%n)["rows"]]
    check(len(limits)==12 and max(limits)<=109,"growth")
    rows = []
    for i,ev in enumerate(bank):
        w = odd[i]["coefficients"]
        alt = odd[(i+1)%76]["coefficients"]
        probes = []
        for k,t in product(ANG,TIMES):
            z = 10+1j*t
            value,width = reach(ev,k,z)
            reference = series(w,k,z)
            local = 3+1j*t
            gas = product_value(f[i]["gas"],k,local)
            masked = product_value(f[i]["angular"],k,local)
            partial = series(w,k,local,True)
            probes.append(dict(k=k,t=t,center=[value.real,value.imag],width=width,
                               tail=infinite_tail(k,limits[i]) if i<12 else None,
                               reverse=abs(value-reference),reverse_shift=abs(value-series(alt,k,z)),
                               unit=abs(reference-1),gas_partial=abs(gas-partial),
                               local_shift=abs(gas-series(alt,k,local,True)),local_unit=abs(partial-1),
                               gas_vs_angular=abs(gas-masked)))
        rows.append(dict(id=i,edges=triangle(ev),probes=probes))
    def summary(data):
        allq = [q for r in data for q in r["probes"]]
        out = dict(orientation=sum(r["edges"]["agree"] for r in data),
                   overlap=sum(r["edges"]["overlap"] for r in data))
        for name in ("reverse","reverse_shift","width","unit","gas_partial","local_shift",
                     "local_unit","gas_vs_angular","tail"):
            v = [q[name] for q in allq if q[name] is not None]
            out[name] = dict(median=median(v),worst=max(v),count=len(v)) if v else None
        out["beats_unit"] = sum(q["reverse"]<q["unit"] for q in allq)
        out["local_beats_unit"] = sum(q["gas_partial"]<q["local_unit"] for q in allq)
        return out
    return dict(inputs={n:pin(n) for n in ("reverse286.py","score286.json","field270.json","field271.json")},
                rows=rows,all=summary(rows),first12=summary(rows[:12]),last64=summary(rows[12:]))


if __name__=="__main__":
    obj = run()
    print(obj["all"])
    save("reverse286.json",obj)
