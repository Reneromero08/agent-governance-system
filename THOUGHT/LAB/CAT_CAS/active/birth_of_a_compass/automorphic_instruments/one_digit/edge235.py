"""Check a two-way transcript obstruction and the sharp refusal rate of random rank sampling.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh edge235.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 orient a Gaussian catalogue from two individually balanced prime pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed differences of two Gaussian prime pairs under independent row order
OFF-FRAME: calibrates a relative sign from measured magnitudes on a supplied branch
"""

import json
from fractions import Fraction as Q
from math import comb

from bound235 import pins,load
from blind234 import balances,send,receive
from read235 import public_coin
from peel227 import digest,encoded,need,mode,save

U = 10**18
T = 10**12


def obstruction():
    # Same 4-row conflict as in 234 with *twice* as many edges.
    # At distance .001, Bob's exact report works under the opposite frame.
    verts = []
    for i in range(1601):
        u,v = (400-i,400) if i<=800 else (-400,1200-i)
        s = (-1)**i
        x = [-3000+s*u,-1000+s*v,1000+s*v,3000+s*u]
        need(x==sorted(x) and max(map(abs,x))<=4000 and
             max(map(abs,balances(x)))==800,"Margin")
        verts.append(x)
    delta = [max(abs(u+v) for u,v in zip(x,y[::-1],strict=True))
             for x,y in zip(verts,verts[1:]+verts[:1],strict=True)]
    need(delta==[1]*1600+[0],"Near-antipodes")
    r = Q(1,125)
    L = Q(max(delta),1000)*r/(1-r)**2
    cost = L*U/(1-L)
    price = -(-cost.numerator//cost.denominator)
    need(price<U//100000,"Too far")
    return dict(size=len(verts),milli=max(delta),relative=price,unit=U,hash=digest(encoded(verts)))


def sparse():
    bound = load("bound235.json")
    ea,eb = [r["x"]["high"]["ceiling"]*10**6 for r in bound["readers"]]
    n,h = 48,8*T//100
    # Centers in millionths rounded symmetrically. The .08 perturbation
    # keeps all adjacent centers ordered.
    worst = []
    for j in range(24):
        base = [round(Q(4*T*(2*i+1-n),n)) for i in range(n)]
        vals = [v+h*(min(i,n-1-i)==j) for i,v in enumerate(base)]
        need(vals==sorted(vals) and max(map(abs,vals))<=4*T,"Box")
        for z in (1,-1):
            x = [z*v for v in vals]
            p = public_coin(x,x,ea+eb)
            need(p["active"]==1 and p["full"]==1,"Sparse witness")
            for d,k,m in p["counts"]:
                need(k*24==m*d,"Coverage")
            worst.append(p)
    # A pair of nearly balanced opposite ranks fools the discontinuous bit.
    # Others are far from the error band, so the full protocol will answer.
    a = [-3*T+1,-T+h,T+h,3*T+1]
    b = [-3*T-1,-T+h,T+h,3*T-1]
    need(max(abs(u-v) for u,v in zip(a,b))==2 and
         balances(a)[0]*balances(b)[0]<0 and receive(b,ea+eb,send(a,ea+eb))==1,"Tie")
    return dict(k=n//2,h=h,counts=worst[0]["counts"],checks=len(worst),unit=T,
                ea=ea,eb=eb,first_flip=[a,b])


def run(write):
    src = pins("edge235.py","bound235.json","read235.py","blind234.py","peel227.py")
    c,d = obstruction(),sparse()
    print(c,d["counts"])
    save("edge235.json",encoded(dict(inputs=src,cycle=c,sparse=d)),write)


if __name__=="__main__":
    run(mode())
