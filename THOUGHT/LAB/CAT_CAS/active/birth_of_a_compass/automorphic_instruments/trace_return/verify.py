"""Open the predictions and compute determinant-pq paths, Merel sums and Fricke signs.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer hidden dimension, reflection and product laws from anonymous trace waves
OFF-FRAME: prime level newspace, small integer weight, real self-adjoint actions, full trace and bounded Fourier tail
"""
from paths import *
def merel(s,n):
    # a>b>=0, d>c>=0, det=n. Write u=a-b, v=d-c.
    need(n%s.N!=0,"good prime only")
    rows=[[0]*(s.N+1) for _ in s.basis]
    for a in range(1,n+1):
        for v in range(1,n//a+1):
            for u in range(1,a+1):
                c,t=divmod(n-a*v,u)
                if t:
                    continue
                b,d=a-u,c+v
                for j,row in zip(s.basis,rows):
                    row[s.index(a+j*c,b+j*d)]+=1
    return Mat(rows)*s.project
def check(N,r):
    s=Space(N)
    d=s.d
    T=family(s)
    genus=(N+1)//1
    need(12*d==genus-3*(1+(-1 if N%4==3 else 1))-4*(1+(-1 if N%3==2 else 1)),"genus")
    need(r["d"]==d and r["drop"]==d-1 and r["weight"]==2,"dimension")
    for n in U+P:
        need(merel(s,n)==T(n),"independent formula "+str((N,n)))
    W=s.fricke()
    need(W*W==eye(d) and W==-s.op(N),"Fricke")
    need(all(W*T(n)==T(n)*W for n in U+P),"central")
    roots=[str(-trace(W*T(n))/d) for n in U]
    need(N in r["levels"],"excluded scale")
    if "root" in r:
        need(roots==r["root"] and 2*r["plus"]==d-trace(W),"root")
    # Direct determinant-pq path images, with no multiplication of T_p and T_q.
    actual=[str(trace(s.op(p*q))/d) for p,q in combinations(P,2)]
    need(actual==r["products"],"products")
    second=waves(T,d,73)
    if "second" in r:
        for x,(l,h) in zip(second,r["second"],strict=True):
            need(l<=x<=h,"spatial return")
    def hits(field):
        return sum(x==z for x,z in zip(actual,r[field],strict=True))
    print(N,d,r["denominator"],r["levels"],r["scalar"],r.get("plus"),hits("means"),hits("crossed"),flush=True)
    return dict(N=N,d=d,actual=actual,scalar=hits("means"),crossed=hits("crossed"),roots=roots,
                check=second,fricke=[str(v) for v in W.charpoly().coeffs()])
if __name__=="__main__":
    need(Path("predictions.sha256").exists(),"unsealed")
    results=[check(n,r) for n,r in zip(load("key"),load("sealed"),strict=True)]
    save("grade",results)
