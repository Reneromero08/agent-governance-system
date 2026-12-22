"""Squarefree tensor reader. Seal all powers of the measured action.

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
guard(["mixed"],"actions")
def infer(row):
    y=dict(zip(cells,row))
    H=Mat([[y[i*j] for j in B] for i in A])
    I=[A[i] for i in piv(H.transpose())]
    J=piv(H)
    d=len(J)
    inv=Mat([[y[i*B[j]] for j in J] for i in I]).inv()
    x=inv*Mat([[y[i*j] for j in B] for i in I])
    base=Mat([[y[B[j]] for j in J]])
    left=Mat([[y[i*B[j]] for j in J] for i in A])
    need(left*x==H,"base")
    motions=[]
    rows=[]
    for p in P:
        t=inv*Mat([[y[i*p*B[j]] for j in J] for i in I])
        need(all(s*t==t*s for s in motions),"noncommuting")
        need(left*t*x==Mat([[y[i*p*j] for j in B] for i in A]),"slice")
        motions.append(t)
        seq=[]
        v=base
        for h in range(max(6,d)):
            seq+=ints(v*x)
            v=v*t
        rows.append(seq)
    cross=[integer((base*s*s*t*t*x)[0,0]) for s,t in combinations(motions,2)]
    return dict(d=d,J=J,moments=rows,cross=cross)
data=[infer(row) for row in load("mixed")]
save("actions",data)
print("commuting fits",len(data),"ranks",sorted(set(r["d"] for r in data)))
