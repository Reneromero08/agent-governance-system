"""Exploratory fourth-order separation using only the sealed gas calls.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify302.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover cross-prime constraints from angular channels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 65.85 <= r < 67.35
OFF-FRAME: numerical transfer from filtered gas measurements
"""
from itertools import combinations
from pathlib import Path
import json,sys,hashlib,math


def run():
    raw=Path("pred302.json").read_bytes()
    out=[]
    for i,x in enumerate(json.loads(raw)["calls"]):
        a=x["singles"]
        ij=list(combinations(range(4),2))
        r={(j,k):z-a[j]*a[k] for (j,k),z in zip(ij,x["pairs"],strict=True)}
        base=math.prod(a)+sum(v*math.prod(a[l] for l in range(4) if l not in pair)
                              for pair,v in r.items())
        # Use two paths, neither contains the forecast missing pair.
        u=r[0,2]*r[1,3]
        v=r[0,3]*r[1,2]
        delta=(u+v)/2
        out.append(dict(packet=i,m=x["m"],two=base+delta,three=base+2*delta,
                        separation=abs(delta),pathDifference=abs(u-v)))
    return dict(target=32045,observed=False,source=hashlib.sha256(raw).hexdigest(),forecasts=out)


if __name__=="__main__":
    result=run()
    for m in [4,12]:
        rows=[r for r in result["forecasts"] if r["m"]==m]
        best=max(rows,key=lambda r:r["separation"])
        print(best)
    data=(json.dumps(result,sort_keys=True,indent=1,allow_nan=False)+"\n").encode()
    p=Path("four302.json")
    if sys.argv[1:]==["--write"]:
        with p.open("xb") as f:
            f.write(data)
    if sys.argv[1:] not in (["--check"],["--write"]) or p.read_bytes()!=data:
        raise ValueError("fourth order replay")
