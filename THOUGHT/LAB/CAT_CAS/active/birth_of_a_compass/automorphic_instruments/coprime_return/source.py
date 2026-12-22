"""Build signed inputs directly from Euler's product. No Hecke operators.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate repeated prime action from the prime square coefficient on signed waves
OFF-FRAME: level one holomorphic ring, even bounded weight, exact scalar observations, supplied coprime factorization for interpretation
"""
from design import *
from flint import fmpz_poly as Poly
from random import Random

weights=[42,46,52,58,64,70,76,82,88,94]
def series(m):
    a=[1]+[0]*m
    b=a.copy()
    c=a.copy()
    for i in range(1,m+1):
        for j in (i,-i):
            t=j*(3*j-1)//2
            if t<=m:
                c[t]=(-1)**i
        x,y=240*i**3,-504*i**5
        for j in range(i,m+1,i):
            a[j]+=x
            b[j]+=y
    return Poly(a),Poly(b),Poly([0,1])*Poly(c).pow_trunc(24,m)

def basis(k,abc,m):
    E,F,D=abc
    d=k//12-int(k%12==2)
    a,b=next((a,b) for a in range(5) for b in range(2) if 4*a+6*b==k-12*d)
    out=[]
    for j in range(1,d+1):
        g=D.pow_trunc(j,m+1)
        if a:
            g=g.mul_low(E.pow_trunc(a,m+1),m+1)
        h=b+2*(d-j)
        if h:
            g=g.mul_low(F.pow_trunc(h,m+1),m+1)
        need(g[j]==1 and all(g[i]==0 for i in range(j)),"leading index")
        out.append(g)
    return out

if __name__=="__main__":
    rows=[]
    m=max(cells)
    abc=series(m)
    for k in weights:
        for j,g in enumerate(basis(k,abc,m)):
            rows.append(([k,j+1],[int(g[n]) for n in cells],[int(g[n]) for n in primes]))
    Random(225171).shuffle(rows)
    for name,r in zip(["key","mixed","singles"],zip(*rows)):
        save(name,list(r))
    print(len(rows),len(cells),len(primes))
