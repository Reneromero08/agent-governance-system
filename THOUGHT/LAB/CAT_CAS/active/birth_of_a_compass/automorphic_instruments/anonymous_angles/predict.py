"""Commit the proposed fourth harmonic and a prime-blind suppressor.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer shared angular recurrence and forecast withheld infinite Hecke waves on unfamiliar fields
OFF-FRAME: integer Dirichlet frequencies, bounded log coefficients and quadratic grammar, then a declared class-one model
"""
from common_a import *
guard(["heard","laws"],"forecast")
rows=coeff(load("heard"))
laws=load("laws")
out=[]
duplicates=[]
for f in laws["accepted"]:
    if not f["order"]:
        continue
    i,j,k=f["order"]
    a,b,c=[rows[t] for t in (i,j,k)]
    S=laws["supports"][i]
    pred={}
    for q in S:
        x=b[q]/a[q]
        pred[str(q)]=dict(slope=put(x),next=put(x*c[q]-b[q]))
    r=b[S[0]]/a[S[0]]
    # Coefficients of the chosen row, at all positions after the first.
    veto={str(q):put((b[q]-r*a[q])/(1+abs(r))) for q in S[1:]}
    for x in range(3):
        for y in range(3):
            if x==y:
                continue
            t=[a,b,c]
            t[x]=t[y]
            u,v,w=t
            duplicates.append(all((u[q]**2-v[q]**2+u[q]*w[q]).contains(0) for q in S))
    out.append(dict(order=[i,j,k],prime=S[0],forecast=pred,veto=veto))
save("forecast",dict(sets=out,duplicate_substitutions=duplicates))
print("relations",len(out),"duplicate substitutions passing",sum(duplicates),"/",len(duplicates))
