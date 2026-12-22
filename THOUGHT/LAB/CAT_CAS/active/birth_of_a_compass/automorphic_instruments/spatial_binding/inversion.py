"""Independent rank check in actual modes and a third depleted continuation.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: choose a shared spatial measurement to challenge crossed gas records
OFF-FRAME: supplied copy model, local Hecke rule and coherent spatial projection
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"two_masks"))
from observe import read,save,need,guard
from flint import ctx,arb,acb
from itertools import product
ctx.prec=192
check=sys.argv[1:]==["--check"]
need(check or not sys.argv[1:],"args")

from math import isqrt
from functools import lru_cache
from flint import fmpq,fmpq_mat,arb_mat
from hashlib import sha256
from audit import theta
ctx.prec=224


@lru_cache(None)
def shell(n):
    # Fourth power harmonic with z=(a+i*b*sqrt(19))/2. Use both signs.
    limit=isqrt(4*n)
    numer=0
    for b in range(-isqrt(4*n//19),1+isqrt(4*n//19)):
        for a in range(-limit,limit+1):
            if a*a+19*b*b==4*n and (a-b)%2==0:
                numer+=a**4-114*a*a*b*b+361*b**4
    return fmpq(numer,32*n*n)


def ranks(H,sign):
    M=H*H
    div=[h for h in range(2,H+1) if not M%h]
    cols=[h for h in div if h<H or sign==1]
    # Use sqrt(h)*c_h as the independent variable. The reflected
    # coefficient in that unit is sign*H/h, so all entries are rational.
    def row(n):
        def at(h):
            return 0 if n%h else shell(n//h)
        return [at(h)+(sign*fmpq(H,h)*at(M//h) if h!=H else 0) for h in cols]
    gas=[row(n) for n in sorted(set(div+[M//h for h in div])) if n%15]
    missing=[h for h in cols if h%15==0 and (M//h)%15==0]
    def rank(extra):
        return fmpq_mat(gas+[row(x) for x in extra]).rank()
    n=len(cols)
    need(n-rank([])==len(missing) and rank(missing)==n,"dimension")
    if missing:
        b=max(missing)
        need(rank(range(1,b))==n-1 and rank(range(1,b+1))==n,"tight cutoff")
    if H==105 and sign==1:
        need(rank([2,4,6,12,10,20,30,60])<n,"eight escaped")
    return dict(H=H,sign=sign,free=n,gas_rank=rank([]),probes=missing)


@lru_cache(None)
def gas2(j):
    # Undepleted theta integral and inert Euler deletion at 2.
    t=j*arb.pi()/(2*arb(105).log())
    s=acb(arb(1)/2,t)
    c=2*arb.pi()/arb(19).sqrt()
    need(theta(19,2,2)==0 and theta(19,2,4)==1,"inert")
    v=acb(0)
    for n in range(1,121):
        a=arb(shell(n))
        need(abs(a-theta(19,2,n))<arb("1e-55"),"shell cross-check")
        if a!=0:
            v+=a*acb(c*n)**(-s)*acb(c*n).gamma_upper(s+2)
    ratio=(arb(122)/121)**3*(-c).exp()
    x=c*121
    need(ratio<1 and x>4,"tail")
    tail=4*121*x**2*(-x).exp()/(1-ratio)
    base=acb(2*v.real+arb(0,tail.upper()))*acb(c)**s/(s+2).gamma()
    masked=base*(1-acb(2)**(-2*s))
    need(abs(masked)>0,"masked zero")
    return t,masked


def transfer(sign,probes):
    H=105
    target={15:arb(1)/3,105:-arb(2)/5}
    matrix=[]
    rhs=[]
    nonzero=[]
    for j in ([0,1] if sign==1 else [1]):
        t,b=gas2(j)
        nonzero.append(float(abs(b).lower()))
        def term(h):
            return acb(0,-t*arb(h).log()).exp()
        # Construct the new masked value without using the real inverse.
        poly=term(1)+sign*term(H*H)
        for h in probes:
            poly+=target[h]*(term(h)+(sign*term(H*H//h) if h!=H else 0))
        observed=b*poly
        noise=arb(0,arb("1e-18").upper())
        a=(observed+acb(noise,noise))/b-term(1)-sign*term(H*H)
        a/=term(H)
        rhs.append([a.real if sign==1 else a.imag])
        row=[]
        for h in probes:
            z=t*(arb(H)/h).log()
            row.append((1 if h==H else 2*z.cos()) if sign==1 else 2*z.sin())
        matrix.append(row)
    mat=arb_mat(matrix)
    need(abs(mat.det())>0,"singular")
    recovered=mat.solve(arb_mat(rhs))
    for i,h in enumerate(probes):
        need(recovered[i,0].contains(target[h]),"wrong")
    return dict(sign=sign,masked_moduli_lower=nonzero,det=float(mat.det().mid()),
                max_radius=float(max(x.rad() for x in recovered.entries())))


if __name__=="__main__":
    need(sha256(Path("INVERSION.md").read_bytes()).hexdigest()=="2598be47e61de317b17bf77972969d5d81bcee7d4b14f08c15550adbb39050c6","freeze")
    results=[ranks(H,sign) for H,sign in product((14,15,30,60,105,210),(1,-1))]
    third=[transfer(z["sign"],z["probes"]) for z in results if z["H"]==105]
    save("dimensions",dict(results=results,third=third),check)
    print(results,third)
