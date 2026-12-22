"""Enclose the actual Hecke partner without reading its coefficients.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error fourth.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired Hecke span over fourth certified Picard window
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window
"""
import hashlib
import json
from math import isqrt
from pathlib import Path
import sys

M = Path("../picard_mellin").resolve()
sys.path.insert(0,str(M))
from rebuild import CODE,CENTER,OLD,restrict,require


def pin(path,digest):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest()==digest,str(path))
    return data


def enclose():
    restrict({CODE,CENTER})
    pin(CODE,"ca20bced8b8b211f0a59e17caa18175ad4ff3095539de8a122fbadef25b1fc87")
    center = json.loads(pin(CENTER,"45e17186b56554600e08dbc54e856039c222cb23c4e0f90fba8e4c6da773ee03"))[3]
    sys.path.insert(0,str(OLD))
    import proof301 as p
    p.ctx.prec,p.ctx.threads = 512,1
    p.MODES = sorted((a*a+b*b,a,b) for a in range(1,43) for b in range(a+1)
                     if a*a+b*b<=42**2)
    p.MS = [n for n,_,_ in p.MODES]
    p.CAP = [isqrt(n)//2+1 for n in p.MS]
    p.L = sum(n<=22**2 for n in p.MS)
    p.IDS = list(range(p.L))
    p.LEFT,p.RIGHT = range(51,73,3),range(52,128,5)

    def spatial(t,h):
        rows = []
        for j in range(1,21):
            theta = p.arb.pi()*j/84
            x,y = 2*p.arb.pi()*t*theta.cos(),2*p.arb.pi()*t*theta.sin()
            u = [(x*i).cos() for i in range(43)]
            v = [(y*i).cos() for i in range(43)]
            rows.append([p.fixed(h*(u[a]*v[b]+u[b]*v[a])/(2 if b==0 or a==b else 1))
                         for n,a,b in p.MODES])
        return rows

    p.spatial = spatial
    inputs,panels,der,fees,shell,pair = p.geometry()
    # Even inversion requires a difference. The absolute derivative costs stay the same.
    panels = [(i,j,x,[[-u for u in row] for row in y]) for i,j,x,y in panels]
    A,_ = p.equations(center,inputs,panels)
    duals = p.dual_fees(A,p.proposal(A),der,pair)
    info = p.close(duals,fees,shell,10)
    # Use only the unconditional intermediate price. No inference from
    # the optional supremum feedback of the odd-sector code.
    require(p.MODES[0]==(1,1,0) and len(A)==2560,"basis")
    rows = []
    for (_,a,b),(u,v,w) in zip(p.MODES[:p.L],info["price"],strict=True):
        radius = v+1200*w
        rows.append([a,b,(u-radius)//p.W,p.ceiling(u+radius,p.W)])
    require(rows[0]==[1,0,p.Q,p.Q],"unit")
    return dict(center=center,scale=p.Q,columns=len(p.MS),rows=rows)


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    old = json.loads(Path("fourth.json").read_bytes()) if sys.argv[1:] else None
    result = enclose()
    if sys.argv[1:]:
        require(old==result,"even drift")
        print("Even partner reconstructed")
    else:
        print(json.dumps(result,separators=(",",":")))
