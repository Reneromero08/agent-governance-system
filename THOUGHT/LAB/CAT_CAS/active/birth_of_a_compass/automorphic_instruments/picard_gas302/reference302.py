"""Blind second census and odd signs. Never read the first locations.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify302.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover cross-prime constraints from angular channels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 65.85 <= r < 67.35
OFF-FRAME: numerical transfer from filtered gas measurements
"""
from scan302 import locate,kernel,Odd,np
from sensor302 import Grid,shells,series

TARGETS=(493,1105,2465)


def run():
    scan=locate(True)["free"]
    g=Grid(30,58)
    rows=[]
    for loc in scan:
        if not loc["accepted"]:
            continue
        k=kernel(loc["r"])
        res,table=shells(k,g,TARGETS,True)
        odd=Odd(28,k,None)
        matrix=odd.constraints(61,(.513,.568,.623))
        modes=list(zip(odd.u,odd.v,strict=True))
        # Extract the signed direction without fixing the first component.
        sc=np.linalg.norm(matrix,axis=0)
        x=np.linalg.svd(matrix/sc,full_matrices=False)[2][-1]/sc
        values=[float(x[modes.index(p)]) for p in [(2,1),(3,2),(4,1),(5,2)]]
        rows.append(dict(r=k.r,res=res,odd=values,
                         target=[series(table,m) for m in (4,12)]))
    return dict(scan=scan,rows=rows)
