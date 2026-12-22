"""Compile an identity using only the calibration grid and level-one rules.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error learn.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a deleted local trace from calibrated wave returns
OFF-FRAME: theory with supplied Hecke recurrence, dilation and inversion grammar
"""
from collections import Counter
from fractions import Fraction as F
from math import isqrt,lcm
import json
from pathlib import Path
import sys
from flint import acb,arb,ctx,fmpz_poly,fmpq_poly,fmpq


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def recover(grid):
    need(len(grid)==64,"grid")
    data = [acb(*point)/10**80 for point in grid]
    out = []
    for n in range(1,33):
        # The DFT alias n+64j is bounded by (n+64j)^7 exp(-64 pi j).
        pi = arb.pi()
        gain = (pi*n).exp()
        r = (-64*pi).exp()
        fee = 2*gain/10**80+(n+64)**7*r/(1-2**7*r)
        need(fee<arb("1e-34"),"alias")
        z = sum(t*acb(-arb(n*j)/32).exp_pi_i() for j,t in enumerate(data))*gain/64
        pair = []
        for t in (z.real,z.imag):
            v = int((t+arb(1)/2).floor().unique_fmpz())
            need(abs(t-v)+fee<arb(1)/4,"nonintegral")
            pair.append(v)
        out.append(pair)
    return out


def infer(ref,profile):
    seq = []
    for (a,b),(u,v) in zip(ref,profile,strict=True):
        need(b==0 and a!=0 and u%a==v%a==0,"unpaired")
        x,y = u//a,v//a
        need(x*x+y*y<=1,"illegal phase")
        seq.append((x,y))
    possible = [d for d in range(2,17) if seq[d:]==seq[:-d]]
    need(possible,"aperiodic")
    q = min(possible)
    row = [seq[q-1]]+seq[:q-1]
    p = next((j for j in range(2,q+1) if row[j%q]==(0,0)),None)
    need(p and all(p%i for i in range(2,p)),"missing prime")
    n = q
    while n%p==0:
        n //= p
    need(n==1 and all((z==(0,0))==(j%p==0) for j,z in enumerate(row)),"support")
    return q,p,row


def unmask(q,p,row):
    # Exact Fourier interpolation in Z[zeta]. Multipliers at erased
    # residues can vary, adding a constant on each frequency coset.
    L = lcm(q,4)
    phi = fmpz_poly.cyclotomic(L)
    z = fmpz_poly([0,1])
    def root(j):
        return z**(j%L)%phi
    inv = [(a-b*root(L//4))%phi for a,b in row]
    full = [sum((inv[n]*root(-L*j*n//q) for n in range(q)),fmpz_poly([]))%phi
            for j in range(q)]
    def key(v):
        return tuple(map(int,v.coeffs()))
    weights = list(full)
    minimum = 0
    for r in range(q//p):
        ids = list(range(r,q,q//p))
        hist = Counter(key(full[j]) for j in ids)
        # Among ties prefer the result with the earliest support.
        freq = max(hist.values())
        minimum += p-freq
        mode = min((v for v in hist if hist[v]==freq),
                   key=lambda v:[j for j in ids if key(full[j])!=v])
        for j in ids:
            weights[j] -= fmpz_poly(list(mode))
    shifts = [[j,list(key(w))] for j,w in enumerate(weights) if w]
    need(len(shifts)==minimum,"support bound")
    for n,(a,b) in enumerate(row):
        mask = a+b*root(L//4)
        transfer = sum((weights[j]*root(L*n*j//q) for j in range(q)),fmpz_poly([]))
        need(mask*transfer%phi==fmpz_poly([q*int(bool(a or b))]),"wrong response")
    simple = [(a+b*root(L//4))*root(L*n//4)%phi for n,(a,b) in enumerate(row) if a or b]
    return dict(order=L,shifts=shifts,minimum=minimum,
                quarter_alone=all(v==simple[0] for v in simple))


def compile_return(p):
    # X is a_p / p^(k/2), including the local determinant 1/p.
    X = fmpq_poly([0,1])
    one = fmpq_poly([1])
    h = [one,X]
    for _ in range(2,10):
        h.append(X*h[-1]-h[-2]*fmpq(1,p))
    def convolution(a,n):
        return sum((a[j]*h[n-j] for j in range(min(len(a),n+1))),fmpq_poly([]))
    v = [one]
    for n in range(1,6):
        v.append(-convolution(v,n))
    need(all(not convolution(v,n) for n in range(1,len(h))),"depletion")
    while not v[-1]:
        v.pop()
    # The smallest inversion scale making each dilate integral.
    scale = lcm(*(p**j for j,w in enumerate(v) if w))
    rev = list(reversed(v))
    returns = [convolution(rev,j) for j in range(6)]
    j = next(j for j,u in enumerate(returns) if u.degree()==1 and u[0]==0)
    slope = returns[j][1]
    c = F(int(slope.p),int(slope.q))
    # Round up the in-family envelope including normalized reading error.
    bound = 2*abs(c)
    ticks = 0
    while F(ticks,1000)<=F(1,64) or (F(ticks,1000)-F(1,64))**2<=bound**2/p:
        ticks += 1
    def rep(a):
        return [str(v) for v in a.coeffs()]
    return dict(scale=scale,fold=p**j,slope=str(c),cut_milli=ticks,
                dilations=list(map(rep,v)),returns=list(map(rep,returns)))


def run(data):
    ctx.prec,ctx.threads = 448,1
    def guard(event,args):
        if event in ("open","subprocess.Popen","socket.connect"):
            raise PermissionError(event)
    sys.addaudithook(guard)
    ref = recover(data["reference"])
    out = []
    for record in data["records"]:
        profile = recover(record)
        q,p,row = infer(ref,profile)
        out.append(dict(q=q,p=p,mask=row,**unmask(q,p,row),**compile_return(p)))
        try:
            infer(profile,ref)
        except ValueError:
            continue
        raise ValueError("swapped reference accepted")
    return json.dumps(out,indent=1)+"\n"


if __name__=="__main__":
    need(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    data = json.loads(Path("grid.json").read_bytes())
    if sys.argv[1:]:
        old = Path("instruments.json").read_text()
        need(old==run(data),"instrument drift")
        print("Blind instruments replayed")
    else:
        with Path("instruments.json").open("x") as out:
            out.write(run(data))
