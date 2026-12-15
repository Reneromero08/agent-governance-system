"""Propose complex linear combinations. No numerical proposal certifies a disk.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify269.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test for any globally compatible Picard wave in a log-magnitude packet
BRANCH_STATUS: OPEN
OFF_MOONSHOT: odd spatial inversion on the 76 archived levels with movable low weights
OFF-FRAME: tests compatibility without identifying a physical state
"""
import json
import numpy as np

from levels240 import Radial
from transfer252 import angle
from sample242 import seeds
from peel227 import need,save,mode

FEE=10**12
SITES=(0,113)


def propose():
    # Selected after a pilot on the synthetic packet. No archived fit is used.
    ab=[(a,b) for a in range(2,29) for b in range(1,a) if a*a+b*b<=784]
    a,b=np.array(ab).T
    m=a*a+b*b
    weights=np.array([float(angle(x,64)[1]/angle((2,1),64)[1]) for x in ab])
    B=weights*np.exp(-np.outer(3.5+.435j*np.array(SITES),np.log(m/5)))
    def basis(z):
        u=np.sin(np.outer(2*np.pi*z.real,a))
        v=np.sin(np.outer(2*np.pi*z.imag,b))
        s=np.sin(np.outer(2*np.pi*z.real,b))
        t=np.sin(np.outer(2*np.pi*z.imag,a))
        return (u*v-s*t).reshape(len(h),14,-1)
    h,p=np.array([(h,.057*j) for h in (.52,.61) for j in range(1,12)]).T
    z=p[:,None]*np.exp(1j*(np.arange(14)+.5)*np.pi/56)
    d=h*h+p*p
    L=basis(z)*h[:,None,None]
    R=basis(z/d[:,None])*(h/d)[:,None,None]
    X=2*np.pi*np.outer(h,np.sqrt(m))
    rows=[]
    for i,r in enumerate(seeds()):
        k=Radial(float(r),288)
        A=(L*k(X)[:,None,:]+R*k(X/d[:,None])[:,None,:]).reshape(-1,len(ab))
        V=A[:,1:]
        fit=np.linalg.solve(V.T@V+1e-10*np.eye(V.shape[1]),B[:,1:].T)
        w=(V@fit).T
        need(np.isfinite(w).all() and abs(w).max()<100,"Unstable proposal")
        def snap(y):
            return np.rint(FEE*y).astype(np.int64).tolist()
        rows.append(dict(seed=r,prices=[[snap(v.real),snap(v.imag)] for v in w]))
        if i%16==0:
            print("Seed",i,flush=True)
    return json.dumps(dict(unit=FEE,sites=SITES,rows=rows),separators=(",",":")).encode("ascii")+b"\n"


if __name__=="__main__":
    # A different BLAS may give different valid multipliers. The proof reads
    # the frozen integers and has no dependency on this search or solver.
    save("pair269.json",propose(),mode())
