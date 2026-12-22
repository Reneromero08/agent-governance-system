"""Retrospective rival. What if the observer had been told the trace?

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior
"""
from core import *
guard(["pairs","mirrors"],"economy")
def rival(rows,m):
    n=len(rows[0][0])
    p=isqrt(2*n-1)
    d=(n-p)//2
    V=[]
    for j,(a,b) in enumerate(rows[:(d+1)//2],1):
        t=C(1,R(j)/5)
        diff=[x*t**m["k"]-y for x,y in zip(read(a,75),read(b,75))]
        V.extend([[v.real for v in diff],[v.imag for v in diff]])
    A=Mat(V[:d])
    gram=A*A.transpose()
    I=Mat([[int(i==j) for i in range(n)] for j in range(n)])
    M=I-2*A.transpose()*gram.inv()*A
    ref=Mat([[R(t) for t in row] for row in m["matrix"]])
    need(M.overlaps(ref),"trace-assisted operator")
    error=max(t.rad() for t in M.entries())
    need(error<R("1e-12"),"unclear")
    result=dict(trace=p,minus=d,pairs=(d+1)//2,radius=error.str(6))
    print(result)
    return result
save("economy",[rival(x,y) for x,y in zip(load("pairs"),load("mirrors"))])
