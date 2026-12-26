"""Check the exact cost of suppressing feedback for the locked threshold interface.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: discover global lattice ambiguity hidden by every local quadratic measurement
OFF-FRAME: binary integral positive forms, unlabelled congruence counts, one minimum and binary spatial cutoffs
"""
from base import *
from itertools import combinations


def audit(g,plans,bits,labels):
    idx=sorted(g["labels"],key=lambda i:labels[i][2])
    M=len(idx)
    depth=(M-1).bit_length()
    cuts=[labels[i][2] for i in idx[:-1]]
    policy=plans[idx[0]]
    need(all(plans[i]==policy for i in idx),"public inputs differ")
    need(len(set(cuts))==M-1 and 2**depth==M,"threshold family")
    def trace(i,S):
        return tuple(int(labels[i][2]<=x) for x in S)
    def classes(S):
        return len({trace(i,S) for i in idx})
    distinct=[classes(S) for S in combinations(cuts,depth)]
    need(min(distinct)==max(distinct)==depth+1,"fixed")
    need(classes(cuts)==M,"all thresholds")
    paths=[]
    for i in idx:
        t=policy["tree"]
        path=[]
        for reply in bits[i]:
            path.append(t["at"])
            t=t["yes" if reply else "no"]
        need(tuple(bits[i])==trace(i,path) and len(path)==depth and
             labels[i]==t["form"],"dynamic")
        paths.append(path)
    need(len({tuple(x) for x in paths})==M//2,"adaptation")
    return dict(d=g["d"],size=M,depth=depth,canonical_schedules=len(distinct),
                max_fixed=max(distinct),full_fixed=M-1,paths=paths)


if __name__=="__main__":
    p,b,k=load("policy"),load("bits"),load("secret")
    result=[audit(g,p,b,k) for g in load("audit")["groups"]]
    print("schedules",sum(r["canonical_schedules"] for r in result),
          "fixed",sum(r["size"]*r["full_fixed"] for r in result),
          "live",sum(r["size"]*r["depth"] for r in result))
    save("feedback",result)
