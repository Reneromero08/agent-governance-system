"""Fit once at half height. Check the other heights without fitting again.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single-channel Picard direction from spatial translation and modular inversion
OFF-FRAME: occupied full-level Gaussian waves, registered order four, bounded degree and frequency search
"""
from base_t import *
from itertools import combinations
def mat(r):
    return arb_mat([list(map(unpack,t)) for t in r])
def pack(M):
    return [[box(h) for h in row] for row in M.tolist()]
def inspect(data):
    out=[]
    Ms=[]
    for row in data:
        (F,R),(G,S),(H,T)=[list(map(mat,t)) for t in row]
        need(F[0,1].contains(0) and R[1,0].contains(0),"center")
        r=dict(center=not F[0,0].contains(0),
               reject=[not z[1,0].contains(0) for z in (R,S,T)])
        if not G.det().contains(0):
            M=G.solve(S)
            need((F*M).overlaps(R) and (H*M).overlaps(T),"height test")
            Ms.append(M)
            r["matrix"]=pack(M)
            c=M.trace()/2
            v=c*c-M.det()
            if v>0:
                r["roots"]=[box(c-v.sqrt()),box(c+v.sqrt())]
        out.append(r)
    for m,n in combinations(Ms,2):
        need((m*n).overlaps(n*m),"commutator")
    return out
if __name__=="__main__":
    protect(["observed"],"actions")
    out=list(map(inspect,get("observed")))
    record("actions",out)
    flat=sum(out,[])
    print(sum(h["center"] for h in flat),sum("matrix" in h for h in flat),
          sum("roots" in h for h in flat),[sum(h["reject"][j] for h in flat) for j in range(3)])
