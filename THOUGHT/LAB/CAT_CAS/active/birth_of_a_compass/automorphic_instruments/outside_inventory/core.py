"""Arithmetic primitives. Folded class coordinates and lifted principal ideals.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: expose missing arithmetic waves and challenge them by signed prime readings
OFF-FRAME: ideal class wave in Q(sqrt(-12451)), finite order ray characters and a declared twist family
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import guard,load,save,need
from math import gcd,isqrt,prod
from functools import lru_cache
from flint import fmpz
D=12451
N=4096
LIMIT=20000


def prime(n):
    return n>=2 and all(n%j for j in range(2,isqrt(n)+1))


def split(p):
    return p>2 and pow(-D,(p-1)//2,p)==1


def primes(a,b):
    return [p for p in range(a,b+1) if prime(p)]


def signs(w):
    while w:
        bit=w&-w
        yield bit.bit_length()-1
        w^=bit


def dot(u,v):
    return (u&v).bit_count()%2


def reduce2(a,b):
    need((D+b*b)%(4*a)==0,"ideal basis")
    while True:
        b+=2*a*((a-b)//(2*a))
        c=(D+b*b)//(4*a)
        if a<=c:
            return (a,abs(b),c)
        a=c


def old():
    i,forms=next((i,F) for i,(d,F,_) in enumerate(load("../hidden_euler/secret")) if d==D)
    row=load("../hidden_euler/basis")[i]["phase"][1]
    need(all(t%5==0 for t in row),"class order")
    return {tuple(f):t//5 for f,t in zip(forms,row,strict=True)}


def crt(a,b,p,t):
    need(gcd(a,p)==1,"pair")
    return b+2*a*((t-b)*pow(2*a,-1,p)%p)


def orient(table,a,b,r=5,s=3,k=1):
    folded=table[reduce2(a,b)]
    mixed=table[reduce2(a*r,crt(a,b,r,s))]
    ok={u%5 for u in (folded,-folded) if (u+k)%5 in (mixed,-mixed%5)}
    need(len(ok)==1,"class orientation")
    return ok.pop()


@lru_cache(None)
def root(p):
    t=int(fmpz(-D%p).sqrtmod(p))
    t=min(t,p-t)
    return t if t%2 else t+p


def direction(table,p):
    b=3 if p==5 else root(p)
    return b,1 if p==5 else orient(table,p,b)


def generator(p,b):
    # In the ideal (p^5,(t+sqrt(-D))/2), the shortest element has norm p^5.
    a=p
    t=b
    for j in range(4):
        t+=2*a*((-(t*t+D)//(4*a))*pow(t,-1,p)%p)
        a*=p
    u,v,x,y=2*a,0,t,1
    while True:
        m=u*u+D*v*v
        shift=(m-2*(x*u+D*y*v))//(2*m)
        x+=shift*u
        y+=shift*v
        if x*x+D*y*y>=m:
            break
        u,v,x,y=x,y,u,v
    need(m==4*a and (u-b*v)%p==0 and v%p and (u-v)%2==0,"fifth ideal power")
    return u,v


def auxiliary(q):
    w=2
    while pow(w,(q-1)//2,q)!=q-1:
        w+=1
    i=pow(w,(q-1)//4,q)
    return q,root(q)%q,{1:0,i:1,q-1:2,q-i:3}


def phase(aux,u,v):
    q,t,L=aux
    z=(u+t*v)*pow(u-t*v,-1,q)%q
    return L[pow(z,(q-1)//4,q)]


def mask(p,qs):
    return sum(1<<j for j,q in enumerate(qs) if pow(p,(q-1)//2,q)==q-1)


class Basis:
    def __init__(self):
        self.B={}

    def add(self,v,tag):
        while v:
            j=v.bit_length()-1
            if j not in self.B:
                self.B[j]=v,tag
                return True,tag
            x,y=self.B[j]
            v^=x
            tag^=y
        return False,tag

    def solve(self,v):
        tag=0
        while v:
            x,y=self.B[v.bit_length()-1]
            v^=x
            tag^=y
        return tag


def trace(k,a):
    t=(4*k+5*a)%20
    return min(t,20-t)


def projected(v,kernel):
    return sum(dot(v,z)<<j for j,z in enumerate(kernel))


def reference(table,p,aux):
    b,k=direction(table,p)
    u,v=generator(p,b)
    a=sum(e*phase(q,u,v) for q,e in aux)%4
    return trace(k,a)


def decode(data):
    return [(auxiliary(q),e) for q,e in data["local"] if e]
