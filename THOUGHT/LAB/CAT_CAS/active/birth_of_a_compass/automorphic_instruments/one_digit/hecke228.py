"""Grade from Hecke translates at fixed points using a separate small modular solve.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh hecke228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from functools import lru_cache
from math import gcd
from flint import acb, arb, ctx

from collocate228 import enclose, seeds, omit
from peel227 import P, HERE, digest, encoded, lock, mode, need, save

BASE = (10,78,65)
CHECK = (11,53,43)
SELECT = (31,109,127,149,163)
PREC = 10**18


def reduce_triple(x,y,d):
    while True:
        x -= ((2*x+d)//(2*d))*d
        a = x*x+y*y
        if a>=d*d:
            need(abs(2*x)<=d and 4*y*y>=3*d*d,"Reduction")
            g = gcd(x,y,d)
            return x//g,y//g,d//g
        x,y,d = -x*d,y*d,a
        g = gcd(x,y,d)
        x,y,d = x//g,y//g,d//g


def translates(p,z):
    x,y,d = z
    yield reduce_triple(p*x,p*y,d)
    for k in range(p):
        yield reduce_triple(x+k*d,y,p*d)


def direct(t,r,c):
    # Direct point evaluations. No sampled grid, contour, or Fourier transform.
    @lru_cache(maxsize=1024)
    def vertical(y,d):
        h = arb(y)/d
        out = []
        for j,a in enumerate(c,1):
            z = 2*arb.pi()*j*h
            if z>110:
                break
            v = acb(z).bessel_k(acb(0,t)).real
            out.append(a*h.sqrt()*(v+arb(0,r*(-z).exp()/z)))
        return out,arb(0,omit(len(out)+1,h)/2)
    def evaluate(z):
        x,y,d = z
        f = gcd(y,d)
        a,e = vertical(y//f,d//f)
        return e+sum(v*(arb(2*n*x)/d).sin_pi() for n,v in enumerate(a,1))
    def weight(p,z):
        values = [evaluate(k) for k in translates(p,z)]
        return sum(values)/(arb(p).sqrt()*evaluate(z))
    return weight


def referee(seed):
    # Start from the coarse parameter alone, with a different height, shift
    # and truncation from the producer. No access to center228 or wave228.
    t,r,c = enclose(seed,29,(7,10),(2,5))
    need(r<arb("1e-25"),"Comparison spectrum")
    ctx.prec = 416
    weight = direct(t,r,c)
    values = []
    peak = arb(0)
    for p in P:
        v = weight(p,BASE)
        if p in SELECT:
            need(v.overlaps(weight(p,CHECK)),"Different evaluation point")
        if p<=len(c):
            need(v.overlaps(c[p-1]),"Low Fourier coefficient")
        k = int((v.mid()*PREC+arb(1)/2).floor().unique_fmpz())
        radius = abs(v-arb(k)/PREC).upper()
        need(radius<arb("1e-10"),"Hecke comparison at "+str(p)+" radius "+radius.str(3))
        peak = max(peak,radius)
        values.append(k)
    digits = t.str(29,radius=False)
    need(abs(t-arb(digits))+r<arb("1e-25"),"Parameter output")
    return dict(center=digits,values=values,
                radius=max(1,int((peak*PREC).ceil().unique_fmpz())))


def run(write):
    sealed = {f:digest(lock(f)) for f in ("joint228.json","bias228.json","seeds228.json",
                                          "collocate228.py","shared_log.py")}
    sealed["hecke228.py"] = digest((HERE/"hecke228.py").read_bytes())
    rows = []
    for i,s in enumerate(seeds()):
        row = referee(s)
        print(i,row["radius"],"units of 1e-18",flush=True)
        rows.append(row)
    save("hecke228.json",encoded(dict(inputs=sealed,primes=P,scale=PREC,rows=rows)),write)


if __name__=="__main__":
    run(mode())
