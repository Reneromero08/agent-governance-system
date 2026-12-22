"""Enclose every critical-line segment, including any possible missed pairs.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a missing Euler factor by discovering a finite dilation restoring reflection
OFF-FRAME: weight two prime level cusp spaces, trivial character, odd good Hecke traces and a bounded dilation alphabet
"""
from read import *
from mellin import errors


def cover(weights,e,rad):
    def evaluate(t,der=False):
        total=R(0)
        for j,w in enumerate(weights):
            u=R(j)/16
            if e==1:
                total+=w*(-u*(u*t).sin() if der else (u*t).cos())
            else:
                total+=w*(u*(u*t).cos() if der else (u*t).sin())
        return total+rad
    def sign(x):
        z=evaluate(R(x))
        need(not z.contains(0),"ambiguous endpoint")
        return 1 if z>0 else -1
    hits=[]
    count=0
    def visit(a,b,depth):
        nonlocal count
        count+=1
        t=R((a+b)/2,(b-a)/2)
        if not evaluate(t).contains(0):
            return
        v=evaluate(t,True)
        if v.contains(0):
            need(depth<18,"depth")
            visit(a,(a+b)/2,depth+1)
            visit((a+b)/2,b,depth+1)
            return
        if a==0 and e==-1:
            return
        s=sign(a)
        if s==sign(b):
            return
        while b-a>Q(1,10**9):
            mid=(a+b)/2
            if sign(mid)==s:
                a=mid
            else:
                b=mid
        hits.append([str(a),str(b),s])
    visit(Q(0),Q(5,4),0)
    return dict(cells=count,brackets=hits,end=sign(Q(5,4)))


def scan(b,f):
    N=b["level"]
    c=2*R.pi()/R(N).sqrt()
    roots,v,_,_,G=algebra(b)
    aa=[R(r["a"]) for r in f["series"]]
    a=[[],[R(1)]*len(roots)]
    for n in range(2,145):
        p=gcdprime(n)
        coef=aa if p==2 else v[p]
        x=[x*y for x,y in zip(coef,a[n//p])]
        if not n%(p*p):
            x=[u-p*y for u,y in zip(x,a[n//(p*p)])]
        a.append(x)
    def kernel(j):
        h=(R(j)/16).exp()
        q=(-c*h).exp()
        return [h*q**n/(8 if j else 16) for n in range(1,145)]
    values=(A([kernel(j) for j in range(81)])*A(a[1:])).transpose().tolist()
    rad=errors(c)
    return [cover(w,r["sign"],rad) for w,r in zip(values,f["series"],strict=True)]


if __name__=="__main__":
    guard(["signals","forecast"],"brackets")
    data=[scan(b,f) for b,f in zip(load("signals"),load("forecast"),strict=True)]
    for rows in data:
        print(sum(r["cells"] for r in rows),[len(r["brackets"]) for r in rows])
    save("brackets",data)
