"""Commit shuffled cusp dilations, open one value per mask, reply on the chosen cut.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: detect interacting prime directions by finite differences and transfer the cut
OFF-FRAME: bounded multiaffine integer dilation family, five primes, one unused axis, deleted series oracle
"""
import sys
from pathlib import Path
from itertools import combinations
from functools import cache
from math import prod
from flint import acb,arb,ctx
base=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(base/"two_masks"))
from observe import read,save,guard,need
ctx.prec=416

from secrets import SystemRandom
sys.path.insert(0,str(base/"blind_concurrence"))
import emit as E
ctx.prec=416
E.FACTORS.update({24:[2,4,6,12],32:[4,4,8,8],36:[6]*4})
P=[2,3,5,7,11]
S=[acb(arb(7)/6),acb("0.5","1.91"),acb("0.37","2.61")]


def partitions(ps):
    if not ps:
        yield []
        return
    for part in partitions(ps[1:]):
        yield [[ps[0]]]+part
        for k,g in enumerate(part):
            yield part[:k]+[[ps[0]]+g]+part[k+1:]


def panel():
    shapes=[]
    for r in P:
        for groups in partitions([p for p in P if p!=r]):
            for mode in range(2):
                c={1:1}
                for g in groups:
                    f={1:1,prod(g):1}
                    if mode:
                        f={prod(z):1 for j in range(len(g)) for z in combinations(g,j)}
                        if len(g)==1:
                            f[g[0]]=-1
                    c={a*b:u*v for a,u in c.items() for b,v in f.items()}
                shapes.append(c)
    shapes.extend([{1:1},{1:1,15:1,30:-2}])
    return [[[24,32,36][j%3],(-1)**j,[[d,c[d]] for d in sorted(c)]] for j,c in enumerate(shapes)]


@cache
def wave(N,b,j):
    a,eps,k=E.arithmetic(N,5,b)
    s=S[j]
    g=2*arb.pi()/(5*arb(N).sqrt())
    m=1280
    x=m*g
    rho=(arb(m+1)/m)**3*(-g).exp()
    need(x>4 and rho<1 and k==2,"tail")
    err=arb(0,(2*m*m*x*(-x).exp()/(1-rho)).upper())
    def half(v,dual):
        return sum((a[n].conjugate() if dual else a[n])*acb(n)**(-v)*acb(n*g).gamma_upper(v+arb(1)/2)
                   for n in range(1,m) if not a[n].is_zero())+acb(err,err)
    u=half(s,False)
    w=u.conjugate() if j==1 else half(1-s,True)
    return (u+eps*acb(g)**(2*s-1)*w)/(s+arb(1)/2).gamma()


def tick(key,mask,j):
    N,b,terms=key
    a,_,_=E.arithmetic(N,5,b)
    out=wave(N,b,j)*sum(h*acb(d)**(arb(1)/2-S[j]) for d,h in terms if all(d%p for p in mask))
    for p in mask:
        u=acb(p)**(-S[j])
        out*=1-a[p]*u+(a[p]**2-a[p*p])*u*u
    z=[int((x.mid()*10**87).floor().unique_fmpz()) for x in (out.real,out.imag)]
    need(abs(out-acb(*z)/10**87)<arb("1e-80"),"opening error")
    return z


if __name__=="__main__":
    replay="--check" in sys.argv
    stage=sys.argv[1]
    if stage=="commit" and not replay:
        keys=panel()
        SystemRandom().shuffle(keys)
        save("keys",keys,False)
    keys=read("keys")
    need(len(keys)==152 and sorted(keys)==sorted(panel()),"panel")
    if stage=="open":
        masks=[(p,) for p in P]+list(combinations(P,2))
        save("gas",[[tick(k,m,0) for m in masks] for k in keys],replay)
    if stage=="reply":
        def answer(k,req):
            i,j=req["ask"]
            return [[tick(k,m,t) for m in [[i],[j],[i,j]]] for t in (1,2)]
        save("reply",[answer(k,r) for k,r in zip(keys,read("requests"),strict=True)],replay)
