"""Convert chart pairs to permitted oriented observations before sending.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: acquire masked critical directions by eliminating spatial reflection defects
OFF-FRAME: occupied Picard parents, common calibration, level one reflection, local Hecke recurrence
"""
from base import *
from secrets import SystemRandom
import source
source.files.extend([("../picard_clock/odd","../picard_clock/fourth",2+1j)]+
    [("../picard_"+j+"/odd","../picard_"+j+"/even",2+1j) for j in
     ["completion","twist","registration"]])
def make(i,a):
    w,c,_=source.files[i]
    W,C=source.table(w),source.table(c)
    # Use the loudest retained odd coordinate with its square available.
    def strength(x):
        return float(abs(W[x]).lower())
    options=[(2,1),(3,2),(4,1)]
    anchor=max((p for p in options if norm(p)!=norm(a)),key=strength)
    x,y=anchor
    sq=tuple(sorted([abs(x*x-y*y),2*x*y],reverse=True))
    need(not divides(a,anchor) and not divides(a,sq),"anchor")
    d=(1+C[sq]-C[anchor]**2).sqrt()
    need(d>0 and abs(W[anchor])>0,"retained normalization")
    factor=d/abs(W[anchor])
    rows=[]
    for m in range(1,485):
        for z in source.reps(m):
            x,y=int(z.real),int(z.imag)
            if divides(a,(x,y)):
                continue
            u=max(x,y),min(x,y)
            v=C[u]
            if 0<y!=x:
                v+=factor*W[u]*(1 if x>y else -1)
            rows.append([x,y,*box(v)])
    need(len(rows)>0 and rows[0]==[1,0,Z,Z],"unit")
    return dict(center=get(c)["center"],anchor=list(anchor),rows=rows)
if __name__=="__main__":
    key=[[i,j] for i in range(7) for j in range(8)]
    if "--check" in sys.argv:
        perm=get("key")
        need(sorted(perm)==key,"shuffle")
    else:
        perm=key.copy()
        SystemRandom().shuffle(perm)
    record("key",perm)
    for j,a in enumerate(ideals):
        rows=[make(i,a) for i in range(7)]
        record("mask"+str(j),rows)
