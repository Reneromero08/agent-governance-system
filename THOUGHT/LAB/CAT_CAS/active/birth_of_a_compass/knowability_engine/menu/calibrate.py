"""Enclose raw packet responses at the public sites before signal release.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from common import panels,labels,forms,save,check,S
from flint import arb as R,acb as C,ctx
from fractions import Fraction
from functools import lru_cache
from math import isqrt
ctx.threads=1
ctx.prec=920
PI=R.pi()
SIG=R(5)/4


def interval(z,e):
    r=R(0,e)
    return z+C(r,r)


def word(z):
    def part(v):
        n=int((v.mid()*S+R(1)/2).floor().unique_fmpz())
        check(abs(v*S-n)<1,"calibration precision")
        return n
    return [part(z.real),part(z.imag)]


def row(d,t):
    s=C(SIG,t)
    first=(2*s).zeta()
    second=PI.sqrt()*(s-R(1)/2).gamma()*(2*s-1).zeta()/s.gamma()
    factor=4*C(PI)**s/s.gamma()
    root=R(d).sqrt()

    @lru_cache(None)
    def bessel(u):
        x=PI*root*u.numerator/u.denominator
        return C(x).bessel_k(s-R(1)/2)

    @lru_cache(None)
    def divisor(k):
        return sum(C(R(k)/(j*j))**(s-R(1)/2) for j in range(1,k+1) if k%j==0)

    def half(f):
        a,b,c=f
        y=root/(2*a)
        step=2*PI*y
        q=(-step).exp()
        val=first*C(a)**(-s)+second*C(y)**(1-2*s)*C(a)**(-s)
        out=C(0)
        for k in range(1,80):
            if k*step>100+PI*t/2:
                tail=abs(factor)*3*k*q**k/(1-q)**2*y**(-R(3)/4)
                check(tail<R(2)**-92,"Bessel tail")
                return interval(val+factor*C(a)**(-s)*C(y)**(R(1)/2-s)*out,tail)
            out+=divisor(k)*(PI*k*b/a).cos()*bessel(Fraction(k,a))
        raise ValueError("tail cap")
    fs=forms(d)
    base=half(fs[0])
    rest=[base-half(f) for f in fs[1:]]
    return rest,bessel.cache_info().misses


def quantum(d,j,t):
    lam=2-2*(2*PI*j/d).cos()
    return C(0,-t*lam).exp()


def bank():
    out={}
    for tag,ds in panels():
        lab=labels(tag,ds)
        r=len(lab)
        m=r//2+2
        rows=[]
        calls=0
        print(tag,ds,r,m,flush=True)
        for j in range(1,m+1):
            t=120*R(j)/m
            if tag=="walk":
                z=[quantum(d,i,t) for d,i in lab]
            else:
                z=[]
                for d in ds:
                    v,n=row(d,t)
                    z.extend(v)
                    calls+=n
            check(len(z)==r,"axes")
            rows.append([word(v) for v in z])
            if j%5==0:
                print(tag,j,"sites",calls,"K evaluations",flush=True)
        out[tag]=dict(groups=ds,columns=lab,rows=rows,bessel=calls)
    return out


if __name__=="__main__":
    save("bank16",bank())
