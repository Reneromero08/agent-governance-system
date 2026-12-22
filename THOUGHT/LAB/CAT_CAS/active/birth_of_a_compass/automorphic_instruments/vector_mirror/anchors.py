"""Enumerate indistinguishable registrations and inspect the next action.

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
guard(["mirrors","acts","pilots","guess","integral_left"],"anchors")
def check(m,t,pilot,g,left):
    a,b,c=t["queries"]
    prod=t["products"]
    p=t["period"]
    S=range(len(prod))
    M=Mat([[R(x) for x in row] for row in m["matrix"]])
    # Any registration fixing both must preserve these entry pairs.
    choices=[[j for j in S if M[a,i].overlaps(M[a,j]) and M[b,i].overlaps(M[b,j])] for i in S]
    need(all(1<=len(v)<=2 for v in choices),"pair footprints")
    def search(dct):
        if len(dct)==len(S):
            yield [dct[i] for i in S]
            return
        i=max((i for i in S if i not in dct),key=lambda i:len(choices[i]))
        for v in choices[i]:
            if v in dct.values():
                continue
            if not all(M[i,j].overlaps(M[v,u]) for j,u in dct.items()):
                continue
            yield from search({**dct,i:v})
    regs=list(search({a:a,b:b}))
    need(len(regs)==2 and list(S) in regs,"two registrations")
    perm,=[r for r in regs if r!=list(S)]
    need(perm[c]!=c and sorted([c,perm[c]])==prod[a][b],"swap two requests")
    need(all(sorted(perm[x] for x in prod[i][j])==prod[perm[i]][perm[j]]
             for i in S for j in S),"table")
    need(all(M[i,j].overlaps(M[perm[i],perm[j]]) for i in S for j in S),"mirror")
    heights=[pilot[0]]+pilot[1]
    fixed=[i for i in S if i==perm[i]]
    need(len(fixed)==p and all(row[i]==row[perm[i]] for i in (a,b) for row in heights),"anchors")
    discs=[abs(C(*row[c])-C(*row[perm[c]])).lower() for row in left]
    shifted=abs(C(*g["translated"][c])-C(*g["translated"][perm[c]])).lower()
    zeros=sum(not (abs(x-y)>0) for x,y in
              ((r[c],r[perm[c]]) for r in (read(z,28) for z in heights)))
    res=dict(anchors=[a,b],first=c,other=perm[c],registration=perm,fixed=fixed,heights=len(heights),
        ambiguous_heights=zeros,phase_codes=[g["labels"][i] for i in [c,perm[c]]],
        shifted_gap=shifted.str(7),left_gaps=[x.str(7) for x in discs])
    print(res)
    return res
save("anchors",[check(*z) for z in zip(*map(load,["mirrors","acts","pilots","guess","integral_left"]),strict=True)])
