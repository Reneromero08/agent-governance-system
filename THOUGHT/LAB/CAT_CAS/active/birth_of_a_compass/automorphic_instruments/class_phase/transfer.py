"""Post-panel Picard theorem checks only. Do not generate phase packets from labels.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an erased Euler polynomial and global scale from critical line directions
OFF-FRAME: scalar real reflection, integer scale ceiling, one prime erasure, stable real polynomial grammar
"""
from nine import middle
from common import *
import source
source.files.extend([("../picard_clock/odd","../picard_clock/fourth",2+1j)]+
    [("../picard_"+j+"/odd","../picard_"+j+"/even",2+1j) for j in
     ["completion","twist","registration"]])
def run():
    norms=[2,5,9,13,17]
    floors=[]
    for p,q in product(norms,repeat=2):
        base=[(a*arb(p).log()-b*arb(q).log())/8 for a,b in product(range(3),repeat=2)]
        for j in range(-10,10):
            shift=arb(j).union(arb(j+1))/16
            u=middle([shift+b for b in base])
            need(u<0,"central")
            floors.append(int((-u.upper()*10**6).lower().floor().unique_fmpz()))
    stability=[]
    for i in range(len(source.files)):
        val,_=source.energy(i)
        for m in norms:
            tags=[]
            for w in source.reps(m):
                x,y=val(w)
                r=arb(m).sqrt()
                gap=r+1/r-abs(x+y)
                need(gap>0,"local root")
                stability.append([i,m,int(w.real),int(w.imag),int((gap*10**8).lower().floor().unique_fmpz())])
                tags.append(acb(int(w.real),-int(w.imag))**8/m**5)
            need(len(tags)==(2 if m in [5,13,17] else 1),"generators")
            if len(tags)==2:
                need(not tags[0].overlaps(tags[1]),"orientation")
    return dict(minimum_center_e6=min(floors),stability_e8=stability)
if __name__=="__main__":
    ans=run()
    print(len(ans["stability_e8"]),min(a[-1] for a in ans["stability_e8"]),ans["minimum_center_e6"])
    record("transfer",ans)
