"""Identify a local line and solve for all real divisor weights without a roster.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error reader.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the reflection law with no trusted list of clean masks
OFF-FRAME: integer scale ceiling, scalar completion, local independence outside the scale
"""
import sys,json
from pathlib import Path
from functools import cache
from math import isqrt
from flint import arb,acb,ctx,fmpz_poly
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"two_masks"))
from observe import signal,read,save,need,height,phasor,gamma
ctx.prec=208

from observe import guard
from factor import fit,box
from flint import arb_mat
N=80


@cache
def eigen(k):
    # E4, E6 and Delta. Distinct normalizations by leading q and q^2.
    e,f=[1]+[0]*N,[1]+[0]*N
    for i in range(1,N+1):
        for n in range(i,N+1,i):
            e[n]+=240*i**3
            f[n]-=504*i**5
    E,F=fmpz_poly(e),fmpz_poly(f)
    G=E.pow_trunc(3,N+1)
    diff=G-F.pow_trunc(2,N+1)
    delta=fmpz_poly([int(x)//1728 for x in diff.coeffs()])
    need(delta*1728==diff,"Delta")
    a,b=next((i,j) for j in range(2) for i in range(9) if 4*i+6*j==k-12)
    A=delta*E**a*F**b
    if a<3:
        return [(arb(0),a,b,A,None)]
    B=delta**2*E**(a-3)*F**b
    # T2 coefficient at q^2 gives lambda^2=A4+(lambda-A2)B4+2^(k-1).
    v=int(B[4])
    disc=v*v+4*int(A[4]-A[2]*B[4]+2**(k-1))
    need(disc>0,"spectrum")
    return [((v+sg*arb(disc).sqrt())/2-int(A[2]),a,b,A,B) for sg in (-1,1)]


@cache
def coeff(k,i,n):
    x,_,_,A,B=eigen(k)[i]
    an=arb(A[n])+(x*int(B[n]) if B is not None else 0)
    return an/(arb(n).sqrt()*n**(k//2-1))


def free(d,sign):
    return [h for h in range(2,isqrt(d)+1) if not d%h and (h*h!=d or sign==1)]


def local(decision,clock,extra):
    k,d=decision["law"]
    p=decision["clean"]
    rows=fit(p,arb(k-1)/2,d,dict(clock)[p][:1]+extra)
    need(len(rows)==1,"unresolved local sign")
    eta,c,b=rows[0]
    choices=[i for i in range(len(eigen(k))) if (coeff(k,i,p)+c).contains(0)]
    need(len(choices)==1 and b.contains(1),"unresolved line")
    sign=eta*(-1)**(k//2)
    m=len(free(d,sign))
    return dict(k=k,d=d,p=p,i=choices[0],eta=eta,sign=sign,linear=box(c),
                determinant=box(b),request=[[p,j+5,d] for j in range(m)])


def base(k,i,sigma,t):
    s=acb(arb(sigma),t)
    r=arb(k-1)/2
    pi=2*arb.pi()
    need(0<s.real<1,"strip")
    g=(s+r).gamma()
    mul=(-1)**(k//2)*acb(pi)**(2*s-1)
    def half(u):
        return sum(coeff(k,i,n)*acb(n)**(-u)*acb(pi*n).gamma_upper(r+u)
                   for n in range(1,N+1))
    x=pi*(N+1)
    ratio=(arb(N+2)/(N+1))**(k//2+1)*(-pi).exp()
    need(x>k and ratio<1,"bound")
    tail=2*(N+1)*x**(k//2)*(-x).exp()*(1+abs(mul))/(abs(g)*(1-ratio))
    err=arb(0,tail.upper())
    return (half(s)+mul*half(1-s))/g+acb(err,err)


def wave(k,i,z):
    x,a,b,_,B=eigen(k)[i]
    delta=z.modular_delta()
    u,v=z.elliptic_invariants()
    E=3*u/(4*arb.pi()**4)
    F=27*v/(8*arb.pi()**6)
    ans=delta*E**a*F**b
    if B is not None:
        ans+=x*delta**2*E**(a-3)*F**b
    return ans


def unpack(k,d,p,i,sign,values):
    hs=free(d,sign)
    cs={1:arb(1),d:arb(sign)}
    need(len(values)==len(hs) and (d>1 or sign==1),"angles")
    if not hs:
        return cs
    mat=[]
    rhs=[]
    for j,raw in enumerate(values):
        t=(arb(j)+arb("0.5"))*arb.pi()/arb(d).log()
        z=acb(p)**acb(arb("-0.5"),-t)
        H=base(k,i,"0.5",t)*(1-coeff(k,i,p)*z+z*z)
        need(abs(H)>0,"zero reference")
        center=acb(0,t*arb(d).log()/2).exp()
        y=signal(raw)/H*center-center-sign*center.conjugate()
        need((y.imag if sign==1 else y.real).contains(0),"wrong quadrature")
        rhs.append([y.real if sign==1 else y.imag])
        row=[]
        for h in hs:
            u=t*(arb(d).log()/2-arb(h).log())
            row.append((1 if h*h==d else 2*u.cos()) if sign==1 else 2*u.sin())
        mat.append(row)
    weights=arb_mat(mat).solve(arb_mat(rhs))
    for h,c in zip(hs,weights.entries(),strict=True):
        cs[h]=c
        cs[d//h]=sign*c
    return cs


def complex_box(z):
    return [box(z.real),box(z.imag)]


def solve(state,values):
    k,d,p,i,sign=[state[q] for q in ("k","d","p","i","sign")]
    cs=unpack(k,d,p,i,sign,values)
    s=acb(arb("0.37"),arb("1.91"))
    L=base(k,i,"0.37",s.imag)*sum(c*acb(h)**(arb("0.5")-s) for h,c in cs.items())
    z=acb(arb("0.19"),1)/arb(d).sqrt()
    spatial=sum(c*(h*z.imag)**(k//2)*wave(k,i,z*h) for h,c in cs.items())
    return dict(weights=[[h,*box(c)] for h,c in sorted(cs.items())],
                full=complex_box(L),spatial=complex_box(spatial))


if __name__=="__main__":
    guard([],"unused")
    action=local if sys.argv[1]=="local" else solve
    print(json.dumps([action(*a) for a in json.load(sys.stdin)]))
