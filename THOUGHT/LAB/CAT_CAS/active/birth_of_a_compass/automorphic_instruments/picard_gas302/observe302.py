"""Render filtered complex gas samples without fresh target frequencies.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify302.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover cross-prime constraints from angular channels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 65.85 <= r < 67.35
OFF-FRAME: numerical transfer from filtered gas measurements
"""
import json
from pathlib import Path
from scan302 import locate,kernel,np,check
from sensor302 import Grid,support,shells,series


def run():
    scan=locate(False)["free"]
    centers=[r["r"] for r in scan if r["accepted"]]
    known=list(map(float,json.loads(Path("../picard_tail301/centers301.json").read_bytes())))
    g=Grid(28,53)
    u=np.random.default_rng(302)
    t=u.uniform(-9000,9000,192)
    packet=dict(t=t.tolist(),sigma=2.25,train=[],test=[])
    residual=[]
    for cal,rr,name in [(True,known,"train"),(False,centers,"test")]:
        ns=support()+([493,1105] if cal else [])
        check(len(ns)==70+2*cal and (cal or all(n%d for n in ns for d in (493,1105,2465))),"mask")
        packet[name+"N"]=ns
        mat=np.exp(-.5*np.outer(2.25+1j*t,np.log(ns)))
        for r in rr:
            res,c=shells(kernel(r),g,ns,False)
            residual.append(res)
            for m in ([4] if cal else [4,12]):
                z=mat@series(c,m)
                packet[name].append(dict(m=m,re=z.real.tolist(),im=z.imag.tolist()))
    order=u.permutation(len(packet["test"])).tolist()
    packet["test"]=[packet["test"][i] for i in order]
    return dict(packet=packet,order=order,scan=scan,residual=residual)
