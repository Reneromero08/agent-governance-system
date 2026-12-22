"""Score against an explicit multiplication of the parent q products.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate a changed reflection scale from genuine local loss and predict an intact critical value
OFF-FRAME: normalized real modular waves, integer dual expansions, good prime erasures and a separate balanced product model
"""
from verify import direct,load,save,need,Path
from collections import Counter


def check():
    need(Path("decisions.sha256").exists(),"unsealed")
    counts=Counter()
    missed=[]
    window=[]
    for r,d in zip(load("roster"),load("inferred"),strict=True):
        k=len(r["parts"])//2
        L=r["N"]*(r["m"]*r["P"])**2
        need([k,L,r["P"]]==[d["k"],d["L"],d["P"]],"diagnosis")
        a=direct(dict(**r,twist=r["m"]!=1))
        need(d["prefix"]==a[:49],"recovery")
        counts[r["kind"]]+=1
        row=[r["N"],r["m"],r["P"],*d["dual"]]
        if r["P"]!=d["square"]:
            missed.append(row)
        if r["N"]==11 and r["kind"]!="repeat":
            window.append(row)
    need(len(window)==4,"control")
    for N,m,P,u,v,w in window:
        if P==2:
            need(any(q!=m and p==1 and (u,v)==(a,b) and w!=c
                     for _,q,p,a,b,c in window),"rival")
    return dict(counts=dict(counts),missed=sorted(missed),rivals=sorted(window))


if __name__=="__main__":
    out=check()
    print(out)
    save("evidence",out)
