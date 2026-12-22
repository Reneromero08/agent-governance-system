"""Arb proof for angular orders four and eight on a common argument.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide joint equality of two infinite angular gases at a common complex argument
OFF-FRAME: occupied full-level Gaussian windows, normalized Hecke branches, supplied angular laws and reciprocal root bounds
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import need,load,save,guard,ctx
from math import isqrt
from flint import arb as R,acb as C
ctx.prec=240
ctx.threads=1
anchor="../picard_unpaired/"
guard([anchor+"odd",anchor+"cosine"],"joint")
def read(name):
    record=load(anchor+name)
    need(record["center"]=="64.64224840134801","spectral window")
    return {(i,j):R(a).union(R(b))/record["scale"] for i,j,a,b in record["rows"]}
W,E=read("odd"),read("cosine")
d=(E[4,1]**2-E[17,0]).sqrt()
need(W[4,1]==1 and d>0,"normalization")
N=100000
pr=set(range(2,N+1))
for p in range(2,isqrt(N)+1):
    if p in pr:
        pr.difference_update(range(p*p,N+1,p))
split=sorted(q for q in pr if q%4==1)
def chart(q):
    i,j=next((i,j) for i in range(2,23) for j in range(1,i) if i*i+j*j==q)
    return i,j,C(i,-j)**4/q**2
def spectrum():
    for p in split:
        if p>484:
            break
        i,j,z=chart(p)
        c,e=E[i,j]+d*W[i,j],E[i,j]-d*W[i,j]
        a,b,f,g=R(2),R(2),c,e
        for k in range(1,9):
            v=z**k
            yield p**k,2*(f-g)*v.imag/k,2*v.real
            a,b,f,g=f,g,c*f-a,e*g-b
terms=list(spectrum())
need(len(terms)==44*8,"split coefficients")
def tail(s):
    a=(s-1)/2
    beyond=4*(1+R(1)/N)/(1-R(N)**(-a))*R(N)**(1-a)/(a-1)
    for p in split:
        m=9 if p<=484 else 1
        t=R(p)**(-a)
        beyond+=4*(1+R(1)/p)*t**m/(m*(1-t))
    return beyond
def num(v):
    return v.str(22)
def endpoint(s,goal,remove):
    r=2*chart(remove)[2].real
    norm=1+abs(r)
    higher=tail(s)
    code=[]
    individual=[higher,higher]
    for n,c,u in terms:
        weight=R(n)**(-s/2)
        individual[0]+=abs(c)*weight
        individual[1]+=abs(c*u)*weight
        code.append((n,abs(c*(u-r))/norm))
    need(max(individual)<R.pi(),"principal branches")
    lead=next(x for n,x in code if n==goal)
    rest=sum(x*(R(goal)/n)**(s/2) for n,x in code if n!=goal)
    omitted=higher*R(goal)**(s/2)
    gap=lead-rest-omitted
    print("sigma",float(s),"target",goal,"cancel",remove,"lead,other,tail,gap",
          *[a.str(7) for a in (lead,rest,omitted,gap)])
    return dict(real=float(s),target=goal,cancel=remove,slope=num(r),
                lead=num(lead),other=num(rest),tail=num(omitted),gap=num(gap),
                floor=num(gap*R(goal)**(-s/2)),principal=list(map(num,individual)),passed=bool(gap>0))
save("joint",dict(rows=[endpoint(s,q,p) for s,q,p in [(R(9)/2,13,17),(R(9),13,17),(R(9),5,13)]]))
