"""Ball-enclosed spatial samples from independently constructed parity charts.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test a one-class operator identity on genuine Picard waves
OFF-FRAME: supplied automorphy, spectral interval and projected spatial access
"""
from functools import lru_cache
from hashlib import sha256
from fractions import Fraction as F
from pathlib import Path
import json
from flint import arb,acb
from sensor import Q,CENTER,real,check,box


def load(path,digest):
    raw = Path(path).read_bytes()
    check(sha256(raw).hexdigest()==digest,"source drift")
    data = json.loads(raw)
    check(data["center"]==CENTER,"spectrum")
    return data


def tables():
    even = load("../picard_pair/even.json","5e136ef061810906f796893e191482452b111bd5b0a498d7dbc4dfd509cd7993")
    odd = load("../picard_mellin/wave.json","d4d47dd9cf7e43db01a4be9048853bac33246dc65da5189cd3d75141387aac1a")
    check(odd["sup"]==334 and odd["half_width_power"]==10,"envelope")
    E = {(a,b):arb(l).union(arb(h))/even["scale"] for a,b,l,h in even["rows"]}
    O = {(a,b):arb(l).union(arb(h))/odd["scale"] for a,b,l,h in odd["modes"]}
    check(len(E)==208 and len(O)==171 and E[1,0]==O[2,1]==1,"charts")
    d = (2-O[11,2]-3*(O[4,3]/2)**2).sqrt()
    check(0<d<arb(11)/10,"branch")
    return E,O,d


def invert(u,v,h2):
    t = u*u+v*v+h2
    return -u/t,v/t,h2/(t*t)


def reduce_point(u,v,h2):
    # This path knows only translations, inversion and a height threshold.
    for _ in range(20):
        u,v = (x-round(x) for x in (u,v))
        if h2>=F(9,16):
            return u,v,h2
        u,v,h2 = invert(u,v,h2)
    raise ValueError("height")


def source():
    E,O,d = tables()
    pi = arb.pi()
    r = arb(CENTER)
    scale = (pi*r/2).exp()
    shifts = [(arb(j)/100,(arb(j)/100).sin()) for j in (2,6,16,38,70,100,130)]

    @lru_cache(None)
    def radial(h2):
        y = real(h2).sqrt()
        t = 2*pi*y*arb(1).sin()
        # Shell j<=rho<j+1 contains at most 16(j+1) lattice points.
        first = 650*16*23**2*y*(66-22*t).exp()*(pi/(44*t)).sqrt()
        ratio = (arb(24)/23)**2*(-t).exp()
        check(ratio<1 and y>=arb(3)/4,"tail")
        tail = first/(1-ratio)
        kernels = {}
        terms = []
        for (i,j),c in E.items():
            n = i*i+j*j
            if n not in kernels:
                x = 2*pi*arb(n).sqrt()*y
                if x>160:
                    v = arb(0,((pi*r/2+1-x).exp()).upper())
                else:
                    raw = acb(x).bessel_k(acb(0,r))
                    check(raw.imag.contains(0),"imaginary K")
                    bound = []
                    for alpha,s in shifts:
                        t = x*s
                        bound.append(((66*alpha-t).exp()*(alpha*(pi/(2*t)).sqrt()+1/t)).upper())
                    v = raw.real*scale+arb(0,(min(bound)/10**10).upper())
                kernels[n] = y*v
            f = 4*kernels[n]
            terms.append((i,j,c*f/(2 if j==0 or i==j else 1),
                          d*O[i,j]*f if i>j>0 else None))
        return terms,arb(0,tail.upper())

    @lru_cache(None)
    def trig(u):
        return [(2*real(u)*i).sin_cos_pi() for i in range(23)]

    @lru_cache(None)
    def value(u,v,h2):
        terms,err = radial(h2)
        X,Y = trig(u),trig(v)
        e,o = arb(0),arb(0)
        for i,j,a,b in terms:
            e += a*(X[i][1]*Y[j][1]+X[j][1]*Y[i][1])
            if b is not None:
                o += b*(X[i][0]*Y[j][0]-X[j][0]*Y[i][0])
        return e+o+err,e-o+err

    @lru_cache(None)
    def phases(b):
        a,c = b
        q = a*a+c*c
        check(a%q!=0 and q in (5,13),"split representatives")
        return [(F(a*j,q),F(-c*j,q),acb(-2*arb(a*j)/q).exp_pi_i()/q)
                for j in range(q)]

    def sample(b,z):
        a,c = b
        q = a*a+c*c
        u,v,h2 = z
        x,y = a*a-c*c,2*a*c
        u,v,h2 = invert(x*u-y*v,y*u+x*v,q*q*h2)
        pair = [acb(0),acb(0)]
        for dx,dy,w in phases(b):
            f,g = value(*reduce_point(u+dx,v+dy,h2))
            pair[0] += w*f
            pair[1] += w*g
        return [[box(t.real),box(t.imag)] for t in pair]
    return sample
