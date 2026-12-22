"""Separate singular census. Grade exclusively via even cosine measurements.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify300.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 carry a hidden relation across independent coordinate frames
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 64.30 <= r < 65.80
OFF-FRAME: numerical diagnostic of automorphic compatibility
"""
from scan300 import locate,kernel,np
from measure290 import Grid


def read(k,g,second):
    h=k.r/(36*np.pi)
    x,res=g.solve(k,(.97*h,1.07*h,.66) if second else (h,1.11*h,.63))
    c=dict(zip(g.modes,x.tolist(),strict=True))
    def C(z):
        return c[tuple(sorted((int(abs(z.real)),int(abs(z.imag))),reverse=True))]
    R=[2+1j,3+2j,4+1j]
    K=np.empty((3,3))
    for i,p in enumerate(R):
        K[i,i]=1+C(p*p)-C(p)**2
        for j,q in enumerate(R[:i]):
            K[i,j]=K[j,i]=(C(p*q)-C(p*q.conjugate()))/2
    return dict(K=K.tolist(),means=list(map(C,R)),res=float(res))


def run():
    scan=locate(True)
    grids=[Grid(28,53),Grid(30,58)]
    cases=[]
    for row in scan["free"]:
        if row["accepted"]:
            k=kernel(row["r"])
            fits=[read(k,g,i) for i,g in enumerate(grids)]
            cases.append(dict(r=k.r,direct=row["direct"],fits=fits))
            print(k.r,"even",flush=True)
    return dict(scan=scan,rows=cases)
