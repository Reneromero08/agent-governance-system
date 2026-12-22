"""Exact rational projection bound from the blinded boxes only.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rank certificate from unfiltered complex gas values with full infinite tails
OFF-FRAME: Gaussian unit symmetry, real weights, spectral enclosures and supplied Hecke laws
"""
from fractions import Fraction as F
from pathlib import Path
from itertools import product
import json,sys

Z=10**16
def check(x):
    if not x:
        raise ArithmeticError("invalid enclosure")

class I:
    def __init__(self,a,b=None):
        self.l,self.h=F(a),F(b if b is not None else a)
        check(self.h>=self.l)
    def __add__(self,b):
        b=cast(b)
        return I(self.l+b.l,self.h+b.h)
    __radd__=__add__
    def __neg__(self):
        return I(-self.h,-self.l)
    def __sub__(self,b):
        return self+(-b)
    def __rsub__(self,b):
        return -self+b
    def __mul__(self,b):
        b=cast(b)
        s=[x*y for x,y in product([self.l,self.h],[b.l,b.h])]
        return I(min(s),max(s))
    __rmul__=__mul__
    def __truediv__(self,b):
        b=cast(b)
        check(b.l>0)
        return self*I(1/b.h,1/b.l)
    def sq(self):
        return I(0 if self.l<=0<=self.h else min(self.l**2,self.h**2),
                 max(self.l**2,self.h**2))
    def box(self):
        return [int(self.l*Z//1),int(-(-self.h*Z//1))]

def cast(b):
    return b if isinstance(b,I) else I(b)

def unpack(z):
    return [I(F(l,Z),F(r,Z)) for l,r in z]

def residual(row,extra):
    x,y,z,t=[unpack(j)[0] for j in row["shells"][1:5]]
    v=1+y-x.sq()
    e=x+z-x*y
    g=1+y+t-y.sq()-e.sq()/v
    check(g.l>F("0.03129"))
    f=[unpack(j) for j in [row["shells"][5],*extra]]
    a,b,c,d=f
    u=[h-x*l for h,l in zip(b,a)]
    r=[j-y*l-e*h/v for j,l,h in zip(c,a,u)]
    first=[l.sq()+h.sq()/v for l,h in zip(a,u)]
    last=[h.sq()/g for h in r]
    cross=d[1]/2-a[0]*a[1]-u[0]*u[1]/v
    P,Q=[x+y for x,y in zip(first,last)]
    return g,P,Q,first,cross,d[0]

def coeff(n):
    # (2-i)^n / 5^(n/2)
    x,y=1,0
    for _ in range(n):
        x,y=2*x+y,2*y-x
    c,s=F(x*x,5**n),F(y*y,5**n)
    check(c+s==1 and c>0 and s>0)
    return 1-1/(4*c),1/(4*s)-1,2*(s-c)

def proof():
    opening=json.loads(Path("floors.json").read_text())["rows"]
    cases=json.loads(Path("split.json").read_text())["answers"]
    check(len(cases)==2 and cases[0]["index"]!=cases[1]["index"])
    results=[]
    eps=F("0.03")
    for packet in cases:
        i=packet["index"]
        g,P,Q,base,cross,D=residual(opening[i],packet["extra"])
        # Upper bound on the projected variance beyond the initial two columns.
        # If the last Y projection is large, the cross term constrains X.
        q0=F("1.55")
        domains=[]
        if Q.l<=q0:
            domains.append((P,I(Q.l,min(q0,Q.h))))
        if Q.h>q0:
            B=P.h
            if base[1].h<q0:
                cap=(max(abs(cross.l),abs(cross.h))+eps/2)**2/(q0-base[1].h)
                B=min(B,base[0].h+cap)
            if B>=P.l:
                domains.append((I(P.l,B),I(max(q0,Q.l),Q.h)))
        gaps={}
        for n in range(4,25,4):
            alpha,beta,offset=coeff(n)
            drift=I(min(0,alpha,beta)*eps,max(0,alpha,beta)*eps)
            gap=[]
            for p,q in domains:
                err=p*alpha+q*beta+offset+drift-D
                gap.append(max(F(0),err.l,-err.h))
            gaps[str(n)]=int(min(gap)*Z//1)
        results.append(dict(index=i,norm=g.box(),P=P.box(),Q=Q.box(),
                            first=[x.box() for x in base],cross=cross.box(),gaps=gaps))
    for n in results[0]["gaps"]:
        check(max(t["gaps"][n] for t in results)>0)
    return dict(scale=Z,budget=str(eps),rows=results)

if __name__=="__main__":
    data=proof()
    print(data)
    if "--check" in sys.argv:
        check(data==json.loads(Path("residual.json").read_text()))
    else:
        with open("residual.json","x") as f:
            f.write(json.dumps(data,separators=(",",":"))+"\n")
