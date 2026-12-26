"""Public calibration source. The discovery process only reads training.json.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from ledger import HERE,need,read,pin,save,S
from fractions import Fraction
from functools import lru_cache
import sys
import random
sys.path.insert(0,str(HERE.parent/"fields"))
from calibration import matrix,grid,box,catos,derivative,invert,sizes,ctx,R,word
from calibrate import C,interval,row as ordinary
ctx.threads=1
ctx.prec=512
P=R.pi()
fields=read("../fields/waves")["fields"]


def build():
    return [matrix(d,n) for d,n in zip(fields,sizes,strict=True)]


def order():
    key=list(range(sum(sizes)))
    random.Random(190937).shuffle(key)
    return key


def critical(d,t):
    s=C(R(1)/2,t)
    first=(2*s).zeta()
    second=P.sqrt()*(s-R(1)/2).gamma()*(2*s-1).zeta()/s.gamma()
    factor=4*C(P)**s/s.gamma()
    root=R(d).sqrt()

    @lru_cache(None)
    def bessel(r):
        return C(P*root*r.numerator/r.denominator).bessel_k(s-R(1)/2)

    @lru_cache(None)
    def divisor(k):
        return sum(C(R(k)/(j*j))**(s-R(1)/2) for j in range(1,k+1) if k%j==0)

    def half(f):
        a,b,_=f
        y=root/(2*a)
        step=2*P*y
        q=(-step).exp()
        val=first*C(a)**(-s)+second*C(y)**(1-2*s)*C(a)**(-s)
        out=C(0)
        for k in range(1,80):
            if k*step>110+P*t/2:
                tail=abs(factor)*k*q**k/(1-q)**2
                need(tail<R(2)**-94,"Bessel tail")
                return interval(val+factor*C(a)**(-s)*C(y)**(R(1)/2-s)*out,tail)
            out+=divisor(k)*(P*k*b/a).cos()*bessel(Fraction(k,a))
        raise ValueError("tail cap")
    fs=grid(d)
    base=half(fs[0])
    return [base-half(f) for f in fs[1:]],bessel.cache_info().misses


def get(matrices,t,method=critical):
    vals=[]
    count=0
    for d,W in zip(fields,matrices,strict=True):
        v,n=method(d,R(t))
        count+=n
        vals.extend(word(sum(a*b for a,b in zip(w,v,strict=True))) for w in W)
    return vals,count


def train():
    mats=build()
    oracle=catos(256)
    for d in fields:
        x=box(grid(d)[0],64)
        z=invert(derivative(oracle,d),range(1,257))
        need(all(z[4*i-1]==x.get(i,0) for i in range(1,65)),"CatOS counts")
    rows=[]
    count=0
    for t in range(1,25):
        vals,n=get(mats,t)
        count+=n
        rows.append([[v/S for v in vals[i]] for i in order()])
        if t%6==0:
            print(t,count,flush=True)
    save("training",rows)
    save("setup",dict(bessel=count,catos=len(fields)*64,table=pin("training.json"),
                      origin=pin("../fields/waves.json"),acquired=len(rows)*len(rows[0])))


if __name__=="__main__":
    train()
