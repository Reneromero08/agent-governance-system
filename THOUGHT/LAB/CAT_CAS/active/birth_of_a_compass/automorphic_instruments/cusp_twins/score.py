"""Compare both views against direct eta multiplication with the committed labels.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate a changed reflection scale from genuine local loss and predict an intact critical value
OFF-FRAME: normalized real modular waves, integer dual expansions, good prime erasures and a separate balanced product model
"""
from verify import direct,load,save,need,Path,gcd,prod
from collections import Counter


if __name__=="__main__":
    need(Path("paired.sha256").exists(),"unsealed")
    total=Counter()
    for r,v in zip(load("roster"),load("paired"),strict=True):
        parent=direct(dict(**r,twist=r["m"]!=1))[:49]
        obs=[x if gcd(i,r["P"])==1 else 0 for i,x in enumerate(parent,1)]
        need(v["direct"]==obs and v["parent"]==parent,"prefix")
        need(prod(p for p,j in v["visible"])==r["P"],"visible mask")
        total["records"]+=1
        total["visible"]+=bool(v["visible"])
        for p,j in v["visible"]:
            need(j==next(i for i in (1,2) if parent[p**i-1]),"first defect")
            total["prime" if j==1 else "square"]+=1
        total["changed"]+=sum(x!=y for x,y in zip(obs,parent))
    print(total)
    save("two_views",dict(total))
