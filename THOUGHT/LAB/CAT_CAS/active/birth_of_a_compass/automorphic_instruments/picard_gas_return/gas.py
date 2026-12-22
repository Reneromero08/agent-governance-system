"""Enclose filtered samples of a gas missing a whole rational prime.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error read.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer both missing orientations from depleted Picard gas
OFF-FRAME: supplied full-level reflection, coprime products and spectrum
"""
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
import json
from flint import acb,arb,ctx

R = "64.45547594040859"
N = 768
PI = arb.pi
S = 10**16


def need(t,reason):
    if not t:
        raise ValueError(reason)


def load(path,digest):
    raw = Path(path).read_bytes()
    need(sha256(raw).hexdigest()==digest,"source drift")
    data = json.loads(raw)
    need(data["center"]==R,"center")
    return data


def source(p):
    # Drop forbidden norms on ingress, before determining the scale.
    e = load("../picard_pair/even.json","5e136ef061810906f796893e191482452b111bd5b0a498d7dbc4dfd509cd7993")
    w = load("../picard_mellin/wave.json","d4d47dd9cf7e43db01a4be9048853bac33246dc65da5189cd3d75141387aac1a")
    def keep(rows,scale):
        return {(i,j):arb(l).union(arb(h))/scale for i,j,l,h in rows if (i*i+j*j)%p}
    E,O = keep(e["rows"],e["scale"]),keep(w["modes"],w["scale"])
    del e,w
    m,sq = ((4,1),(15,8)) if p==5 else ((2,1),(4,3))
    delta = (1+E[sq]-E[m]**2).sqrt()
    need(delta>0 and abs(O[m])>arb("0.5"),"anchor")
    signed = -delta if m==(4,1) else delta
    rows = {}
    for (i,j),c in E.items():
        n = i*i+j*j
        need(n%p and n<=484,"mask")
        # Each row holds radial, cosine, and imaginary angular coefficients.
        z = acb(i,-j)**4/(n*n)
        if i>j>0:
            a = (2*c,2*c*z.real,2*signed*(O[i,j]/O[m])*z.imag)
        else:
            a = (c,c*z.real,arb(0))
        v = rows.setdefault(n,[arb(0)]*3)
        rows[n] = [x+y for x,y in zip(v,a)]
    need(set(rows)=={i*i+j*j for i in range(1,23) for j in range(i+1)
                      if i*i+j*j<=484 and (i*i+j*j)%p},"coverage")
    for n,v in rows.items():
        count = sum(i*i+j*j==n for i in range(1,23) for j in range(23))
        need(all(abs(x)<650*arb(n).sqrt()*count for x in v),"midpoint envelope")
    return rows


@lru_cache(None)
def gamma(n):
    r = arb(R)
    z = (PI()*r/2).exp()/(32*PI()**(13+n))
    out = []
    for j in range(N+1):
        t = arb(j)/4
        a = acb((12+n)//2,(t+r)/2).gamma()
        b = acb((12+n)//2,(t-r)/2).gamma()
        out.append(z*a*b*acb(0,-t*PI().log()).exp())
    return out


def ticks(rows):
    # Positive and negative j are reconstructed from the three real series.
    a = [[acb(0)]*3 for _ in range(N+1)]
    for norm,v in rows.items():
        w = acb(0,-arb(norm).log()/8)
        base = [u.mid() for u in v]
        for j in range(N+1):
            x = (j*w).exp()/norm**6
            for i in range(3):
                a[j][i] += x*base[i]
    return a


def tail(j,y,n):
    # All unit orbits in shells from j. Optimized contour not required.
    alpha = arb("0.95")
    t = 2*PI()*y*alpha.sin()
    first = 2600*(j+1)**(n+2)*y**(n+1)*(66*alpha-j*t).exp()*(PI()/(2*j*t)).sqrt()
    ratio = (arb(j+2)/(j+1))**(n+2)*(-t).exp()
    need(y>arb("0.79") and ratio<1,"shell")
    return (first/(1-ratio)).upper()


@lru_cache(None)
def bounds(norm,power,k):
    # Only magnitudes for error accounting. These values never set a center.
    u = arb(k)/32+arb(power).log()/2
    x = 2*PI()*arb(norm).sqrt()*u.exp()
    cap,d = [],[]
    for a in (2,6,16,38,70,95,120,140):
        alpha = arb(a)/100
        t = x*alpha.sin()
        v = (66*alpha-t).exp()
        f = (PI()/(2*t)).sqrt()
        cap.append((v*f).upper())
        d.append((v*(alpha*f+1/t)).upper())
    b = min(cap)
    if x<122:
        with ctx.workprec(512):
            # Include uncertainty in x and r by computing at enclosed arguments.
            z = acb(2*PI()*arb(norm).sqrt()*(arb(k)/32+arb(power).log()/2).exp()).bessel_k(acb(0,arb(R)))
            need(z.imag.contains(0),"K reality")
            b = min(b,(abs(z.real)*(PI()*arb(R)/2).exp()).upper())
    return b,(min(d)/10**10).upper()


def interval(v,r):
    def lo(t):
        return int((t*S).lower().floor().unique_fmpz())
    return [lo(v-r),-lo(-v-r)]


def filter_rows(rows,a,power,k):
    u = arb(k)/32+arb(power).log()/2
    y = u.exp()
    need(arb("0.8")<y<17,"range")
    w = acb(0,-u/4)
    vals,fees = [arb(0)]*3,[arb(0)]*3
    for j in range(N+1):
        x = (j*w).exp()
        for i,n in enumerate((0,4,4)):
            g = gamma(n)[j]*x*(1 if j==0 else 2)
            vals[i] += (g*a[j][i]).real
            fees[i] += abs(g)
    out = []
    for i,n in enumerate((0,4,4)):
        err = tail(22,y,n)+2*arb("1e-25")+fees[i]*arb("1e-24")*y**-11
        for norm,v in rows.items():
            b,d = bounds(norm,power,k)
            err += norm**(n//2)*y**(n+1)*(b*v[i].rad()+d*abs(v[i]))
        out.append(interval(vals[i]*y**-11,err))
    return out


def acquire():
    ctx.prec = 224
    data = []
    for p,J in [(5,3),(13,2)]:
        rows = source(p)
        a = ticks(rows)
        samples = [dict(j=j,k=k,v=filter_rows(rows,a,p**j,k))
                   for j in range(J+1) for k in range(-7,8)]
        # q-adic powers after J require length at least sqrt(q)^(J+1).
        start = 25 if p==5 else 46
        remainder = [interval(arb(0),tail(start,arb("0.8"),n))[1] for n in (0,4)]
        data.append(dict(p=p,J=J,norms=len(rows),samples=samples,tail=remainder))
    return dict(scale=S,masks=data)
