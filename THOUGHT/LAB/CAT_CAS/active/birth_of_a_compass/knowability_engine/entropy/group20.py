"""Reuse the unmodified E19 quadratic search on anonymous rows.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import sys
import numpy as np
from receipts import HERE,pin,read,save,S,need
sys.path.insert(0,str(HERE.parent/"critical"))
from discover import search,partition


def group():
    result=[]
    rng=np.random.default_rng(202006)
    for block in read("learn"):
        rows=np.array(block,dtype=float)/S
        law,edges,linear,n=search(rows)
        _,bad,_,_=search(np.array([rng.permutation(row,axis=0) for row in rows]))
        parts=partition(rows.shape[1],edges)
        print("groups",list(map(len,parts)),"links",len(edges),"sham",len(bad),flush=True)
        result.append(dict(parts=parts,relation=law,linear=linear,laws=n,
                           pairs=len(edges),sham=len(bad)))
    save("groups",dict(groups=result,calibration=pin("learn.json"),
                       method=pin("../critical/discover.py")))


if __name__=="__main__":
    group()
