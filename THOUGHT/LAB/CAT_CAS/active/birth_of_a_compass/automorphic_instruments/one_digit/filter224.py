"""Apply the registered common grid to log magnitudes of finite product simulations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh filter224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a representation before seeing any comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic pressure test on synthetic finite products
OFF-FRAME: estimates individual Hecke weights and locates frequency confusion
"""
from fractions import Fraction as Q
from math import comb, pi, log, prod
import numpy as np

from band220 import frozen
from digitbase import HERE, options, check, finish, pins, require
from shared_log import P, A, verify, envelope, prime, cost

SRC = ("filter224.py","shared_log.py","FILTER_PLAN224.md","band220.py",
       "t224_eleven.json","t224_weights.json")
EXTRA = tuple(p for p in range(167,212) if prime(p))
SIGMA = 7/5
ERROR = 9.999e-6


def sample_weights(r,m):
    l = A*m
    steps = r*(l-1)//2
    require(r%2==0 and cost(r,m)==steps+1,"Length")
    def multiplicity(i):
        return sum((-1)**k*comb(r,k)*comb(i-k*l+r-1,r-1) for k in range(i//l+1))
    nums = [multiplicity(i)*(2 if i>steps else 1) for i in range(steps,2*steps+1)]
    require(sum(nums)==l**r and min(nums)>0,"Weight mass")
    w = np.array([n/l**r for n in nums])
    t = 2*pi*np.arange(len(w))/A
    for x in (log(128/127),log(137/139),log(163),log(139*163)):
        actual = w@np.cos(t*x)
        response = (np.sinc(l*x/A)/np.sinc(x/A))**r
        require(abs(actual-response)<1e-11,"Convolution")
    return w,t


def hidden(i,inputs,values):
    require(tuple(inputs["primes"])==P[:11],"Prime order")
    row = values["rows"][i]
    return ([x/10**6 for x in inputs["packets"][i]]+
            [row["values"][str(p)][0] for p in P[11:]]+
            [2*(-1)**(i+j) for j,p in enumerate(EXTRA)])


def generate(x,t):
    # Direct multiplication of the finite normalized Euler product.
    factors = P+EXTRA
    y = np.ones(t.shape,dtype=np.complex128)
    require(len(x)==len(factors) and max(map(abs,x))<=2,"Design coefficients")
    for p,a in zip(factors,x,strict=True):
        u = p**(-2.5)
        v = p**(-SIGMA)*np.exp((-1j*log(p))*t)
        y *= (1-a*u+u*u)/(1-a*v+v*v)
    require(np.all(np.isfinite(y)) and min(abs(y))>0,"Finite readings")
    out = np.log(np.abs(y))
    for j in (0,1,len(t)//3,len(t)-1):
        def single(p,a):
            s = SIGMA+1j*t[j]
            return (1-a*p**-2.5+p**-5)/abs(1-a*p**(-s)+p**(-2*s))
        alt = log(prod(single(p,a) for p,a in zip(factors,x,strict=True)))
        require(abs(alt-out[j])<1e-10,"Scalar comparison")
    return out


def readers(w,t):
    # Only the sampling design is needed here. Each noise vector is
    # applied to the same transcript for all targets.
    cos = np.cos(np.outer(np.log(P),t))
    readout = 2*(np.array(P)**SIGMA)[:,None]*cos*w
    noise = {"clean":np.zeros(t.shape)}
    for p in (139,163):
        sign = np.sign(cos[P.index(p)])
        for k,e in (("plus",ERROR),("minus",-ERROR)):
            noise[k+str(p)] = -np.log1p(e*sign)
    return readout,noise


def run(args):
    out = "filter224.json"
    require(not args.write or not (HERE/out).exists(),"Existing simulation")
    for f in SRC[1:3]:
        frozen(f)
    src = pins(*SRC)
    best,_ = verify()
    r,m = best["order"],best["m"]
    require((r,m)==(6,80),"Registered grid")
    inputs,weights = check(SRC[-2]),check(SRC[-1])
    require(len(inputs["packets"])==len(weights["rows"])==34,"Admission set")
    rows = {}
    for width in ((m,1) if args.write else (1,m)):
        w,t = sample_weights(r,width)
        matrix,noise = readers(w,t)
        if width==1:
            noise = {"short":noise["clean"]}
        for i in (range(34) if args.write else reversed(range(34))):
            x = hidden(i,inputs,weights)
            y = generate(x,t)
            for arm,perturbation in noise.items():
                result = matrix@(y+perturbation)
                require(np.all(np.isfinite(result)),"Invalid outputs")
                errs = np.abs(result-x[:len(P)])
                if width==m:
                    require(all(a<=float(envelope(p,r,m)) for a,p in zip(errs,P,strict=True)),
                            "Numerical output exceeds analytic bound")
                require(all(abs(a-.03)>1e-10 for a in errs),"Boundary")
                rows.setdefault(arm,[]).append(dict(packet=i,
                     estimates=[format(a,".12f") for a in result],errors=[format(a,".12f") for a in errs],
                     misses=[p for p,a in zip(P,errs,strict=True) if a>.03]))
    stats = {}
    for k,v in rows.items():
        v.sort(key=lambda z:z["packet"])
        peak,i,p = max((float(a),h["packet"],p) for h in v for p,a in zip(P,h["errors"],strict=True))
        stats[k] = dict(max_error=peak,packet=i,prime=p,misses=sum(len(h["misses"]) for h in v),
                        full=sum(not h["misses"] for h in v),n=len(v)*len(P))
    print(stats)
    finish(out,src,args.write,design=best,primes=P,extra=EXTRA,rows=rows,stats=stats,
           tests=dict(full=all(not z["misses"] for k,z in stats.items() if k!="short"),
                      short=stats["short"]["misses"]>0),
           scope="Synthetic finite products through 211 using supplied coefficients through 163. "
                 "Known analytic formula for generating test data, no direct Mellin measurements. "
                 "Floating-point test of the implementation. Estimates and errors shown to 12 places.")


if __name__=="__main__":
    run(options(__doc__))
