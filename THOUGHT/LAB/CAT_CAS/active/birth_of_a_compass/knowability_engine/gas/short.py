"""Cross-check right-side gas samples and the disjoint support obstruction.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: the public prime discriminants and right line.
VERIFICATION INPUTS: frozen prefix endpoint list, CatOS, complete and split Mellin calculations.
"""
from fractions import Fraction as Q
from math import prod
import sys
from flint import acb as C,arb as R,ctx
from design import FIELDS,HERE,load,save,check
from verify import grid,folded
from bank import prime
sys.path.insert(0,str(HERE.parent/"epstein"))
from panel import catos,derivative,invert

ctx.prec=192
ctx.threads=1
PI=R.pi()
SIG=R(5)/4
EPS=R(2)**-32
CUT=2700


def ceiling(x,scale):
    return int((x.upper()*scale).upper().ceil().unique_fmpz())


def constant(d,s):
    # Two zero modes after Poisson summation in the first lattice coordinate.
    f=(1-C(2)**(-s))*(2*s).zeta()
    k=C(2)**(2*s-1)*PI.sqrt()*(s-R(1)/2).gamma()/s.gamma()*(2*s-1).zeta()
    return f+k*(1-C(2)**(s-1))*C(d)**(R(1)/2-s)


def raw(d,s):
    # Split integral at the theta symmetry point. No left-sided samples.
    a=R(d).sqrt()/(2*PI)
    total=C(0)
    for sign,f in zip((1,-1),folded(d)[:2]):
        for n in grid(f,CUT):
            x=C(int(n)/a)
            total+=sign*(x**(-s)*x.gamma_upper(s)+x**(s-1)*x.gamma_upper(1-s))
    value=total/(C(a)**s*s.gamma())
    q=(-1/a).exp()
    rem=2*(a+a*a/(CUT+1))*q**(CUT+1)/((1-q)*a**SIG*abs(s.gamma()))
    return value,rem


def short_checks():
    ds=load("key")["eligible"]
    data=[]
    for t in (0,R(3)/2,5,10):
        s=C(SIG,t)
        pair=[]
        for d in (ds[0],ds[-1]):
            z,rem=raw(d,s)
            v=constant(d,s)
            check(rem<R(10)**-19 and abs(z-v)<rem+R(10)**-45,"Mellin comparison")
            pair.append(v)
        gap=abs(pair[0]-pair[1])
        budget=EPS*sum(max(R(1),abs(z).upper()) for z in pair)
        check(gap>budget+R(10)**-40,"cheap pair")
        data.append(dict(height=float(t),gap_e15=ceiling(gap,10**15),
                         noise_pair_e15=ceiling(budget,10**15),separates=gap>budget))
    oracle=catos(256)
    for d in ds:
        a=invert(derivative(oracle,d),range(1,257))
        check(all(a[4*n-1]==int(n in grid(folded(d)[0],64)) for n in range(1,65)),
              "raw CatOS")
    return data,64*len(ds)


def divided():
    # Uniform over every five eligible nodes in the public interval.
    choices=[d for d in FIELDS if prime(d) and d%8==7]
    for d in choices:
        fs=folded(d)
        check(fs[1][0]==2 and sum(1 if b in (0,a) or a==c else 2
              for a,b,c in fs)%2==1,"odd class group")
    ds=choices[:5]
    check(len(ds)==5,"five scales")
    w=[Q(1,prod(d-e for e in ds if d!=e)) for d in ds]
    pos=sum(x for x in w if x>0)
    weights=[x/pos for x in w]
    check(sum(map(abs,weights))==2 and all(sum(x*d**k for x,d in zip(weights,ds))==0
          for k in range(4)),"annihilation")
    check(2**(2*SIG-1)*PI*3*(1+R(2)**(SIG-1))<60,"constant")
    check(R(100+(R(15)/4)**2).sqrt()<R(107)/10,"derivative")
    global_bound=60*R(255)**4/1536*(R(107)/10)**4*R(65281)**(-R(19)/4)+R(10)**-149
    check(global_bound<EPS,"disjoint collision")
    # Conservative nonzero Fourier estimate in the entire strip |t|<=10.
    q=(-2*PI*63).exp()
    tail=2*4*PI**SIG*8*(5*PI).exp()*3*q/(1-q)**2
    check(tail<R(10)**-150,"Bessel bound")
    return dict(eligible=choices,nodes=ds,signed_weights=list(map(str,weights)),
                uniform_e15=ceiling(global_bound,10**15))


if __name__=="__main__":
    rows,n=short_checks()
    doc=dict(spots=rows,catos=n,divided=divided())
    save("short",doc)
    print(doc)
