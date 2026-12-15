"""Build the two magnitude intervals without seeing a log tick or fit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify269.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test for any globally compatible Picard wave in a log-magnitude packet
BRANCH_STATUS: OPEN
OFF_MOONSHOT: odd spatial inversion on the 76 archived levels with movable low weights
OFF-FRAME: tests compatibility without identifying a physical state
"""
from spatial269 import Q,D,J,setup,matrix,gas,project,omitted
from sample242 import seeds
from grade254 import load
from peel227 import save,encoded,need,mode
from bound235 import pins

SRC=("PLAN269.md","pair269.py","pair269.json","spatial269.py","disks269.py",
     "sample242.py","scan239.json","levels240.json","levels241.json","levels242.json",
     "transfer252.py","bridge256.py","thin256.py","atlas256.py","frame257.py")


def build():
    p=load("pair269.json")
    inputs=pins(*SRC)
    grid=setup()
    b,finite,rest=gas()
    need(tuple(p["sites"])==J and p["unit"]==10**12,"Proposal inputs")
    rows=[]
    for i,(s,row) in enumerate(zip(seeds(),p["rows"],strict=True)):
        need(row["seed"]==s,"Seed order")
        A,fee=matrix(grid,s)
        pred=[project(v,w,A,fee,grid[0],p["unit"]) for v,w in zip(b,row["prices"],strict=True)]
        rows.append(dict(seed=s,estimates=pred))
        if i%10==0:
            print("Spatial",i,flush=True)
    need(len(rows)==76 and inputs==pins(*SRC),"Input change")
    return dict(inputs=inputs,sites=J,scale=Q,spectral_divisor=D,remaining68=finite,
                remaining_infinite=rest,spatial_tail=omitted(),rows=rows)


if __name__=="__main__":
    save("disks269.json",encoded(build()),mode())
