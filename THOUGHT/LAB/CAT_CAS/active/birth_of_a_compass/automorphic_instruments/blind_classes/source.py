"""Gas acquisition by lattices in the retained auxiliary class.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error infer.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind reflection and local recovery on class number three fields
OFF-FRAME: supplied integer scales, gamma family and coprime products
"""
from math import isqrt
from pathlib import Path
from hashlib import sha256
import json,sys,secrets
from flint import arb,acb,ctx

# Q=(q,omega-t), 2*generator(Q^3) = a+b*sqrt(-D).
AUX = {23:(2,0,-3,1),59:(5,0,21,1),83:(7,0,-25,3),107:(11,3,9,7)}
N = 1024
S = 10**41


def need(b,msg):
    if not b:
        raise ValueError(msg)


def lattice(d,q,t):
    # One of z,-z, with z in conjugate Q. Q=O for q=1.
    for v in range(1+isqrt(4*N*q//d)):
        lim = isqrt(4*N*q-d*v*v)
        for u in range(-lim,lim+1):
            if (u-v)%2 or (v==0 and u<=0) or ((u-v)//2+(1-t)*v)%q:
                continue
            m,rem = divmod(u*u+d*v*v,4*q)
            need(not rem,"norm")
            if m%3:
                yield m,u,v


def expansion(d):
    q,t,a,b = AUX[d]
    need(a*a+d*b*b==4*q**3 and ((a-b)//2+t*b)%q==0 and b%q,"auxiliary")
    need((t*t-t+(d+1)//4)%q==0 and 4*q<d,"nonprincipal")
    z = acb(a,b*arb(d).sqrt())
    w = z/z.conjugate()
    h = arb(3).sqrt()
    values = {}
    for j,l in [(1,0),(q,t)]:
        for n,u,v in lattice(d,j,l):
            h0 = acb(u,v*arb(d).sqrt())
            phase = (h0/h0.conjugate())**3
            if j==1:
                terms = (arb(1),phase.real,phase.real)
            else:
                phase *= w
                terms = (arb(-1),-phase.real-h*phase.imag,-phase.real+h*phase.imag)
            ans = values.setdefault(n,[arb(0)]*3)
            for i,c in enumerate(terms):
                ans[i] += c
    need(values[1][0]==1 and all(n%3 for n in values),"erasure")
    return values


def observe(d):
    vals = expansion(d)
    ticks = [[acb(0) for _ in range(145)] for _ in range(3)]
    for n,c in vals.items():
        step = acb(0,-arb(n).log()).exp()
        v = acb(1)/n**16
        for k in range(145):
            for j in range(3):
                ticks[j][k] += v*c[j]
            v *= step
    def snap(z):
        def integer(x):
            return int((x.mid()*S).floor().unique_fmpz())
        a,b = integer(z.real),integer(z.imag)
        need(abs(z-acb(a,b)/S)+1/(14*arb(N)**14)<arb("1e-40"),"point disk")
        return [a,b]
    return [[snap(z) for z in ch] for ch in ticks]


def make(order):
    need(sorted(order)==sorted([[d,s] for d in AUX for s in [1,-1]]),"coverage")
    pkg = {d:observe(d) for d in AUX}
    return [[pkg[d][0],pkg[d][s]] for d,s in order]


if __name__=="__main__":
    ctx.prec = 352
    key,obs = Path("key.json"),Path("gas.json")
    if sys.argv[1:]==["--check"]:
        need(make(json.loads(key.read_text()))==json.loads(obs.read_text()),"replay")
    elif not sys.argv[1:]:
        need(not key.exists() and not obs.exists(),"sealed")
        order = [[d,s] for d in AUX for s in [1,-1]]
        secrets.SystemRandom().shuffle(order)
        record = make(order)
        key.write_text(json.dumps(order)+"\n")
        obs.write_text(json.dumps(record,separators=(",",":"))+"\n")
    else:
        raise ValueError("arguments")
    print("gas",sha256(obs.read_bytes()).hexdigest())
