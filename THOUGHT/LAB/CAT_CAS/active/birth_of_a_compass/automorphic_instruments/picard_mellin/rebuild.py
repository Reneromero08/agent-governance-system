"""Reconstruct the odd spectrum on a disjoint spatial grid.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error rebuild.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one certified odd eigenline, spatial Mellin integral and critical axis
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window
"""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path("..").resolve()
OLD = ROOT/"picard_tail301"
CENTER = OLD/"centers301.json"
CODE = OLD/"proof301.py"


def require(test, reason):
    if not test:
        raise ValueError(reason)


def restrict(allowed):
    def guard(event, args):
        if event == "open" and isinstance(args[0],(str,bytes)):
            raw = args[0]
            path = Path(raw.decode() if isinstance(raw,bytes) else raw).resolve()
            if path.is_relative_to(ROOT) and path not in allowed:
                raise PermissionError(str(path))
    sys.addaudithook(guard)
    for name in ("odd.json","transport.json","challenge.json"):
        try:
            (ROOT/"picard_transport"/name).read_bytes()
        except PermissionError:
            continue
        raise ValueError("historical file access was allowed")


def compute():
    restrict({CODE,CENTER})
    require(hashlib.sha256(CODE.read_bytes()).hexdigest() ==
            "ca20bced8b8b211f0a59e17caa18175ad4ff3095539de8a122fbadef25b1fc87","producer")
    require(hashlib.sha256(CENTER.read_bytes()).hexdigest() ==
            "45e17186b56554600e08dbc54e856039c222cb23c4e0f90fba8e4c6da773ee03","seed")
    center = json.loads(CENTER.read_bytes())[0]
    sys.path.insert(0,str(OLD))
    import proof301 as p
    p.ctx.prec,p.ctx.threads = 512,1

    def spatial(t,h):
        rows = []
        for j in range(1,21):
            theta = p.arb.pi()*j/84
            x,y = 2*p.arb.pi()*t*theta.cos(),2*p.arb.pi()*t*theta.sin()
            a = [(x*i).sin() for i in range(43)]
            b = [(y*i).sin() for i in range(43)]
            rows.append([p.fixed(h*(a[u]*b[v]-a[v]*b[u])) for _,u,v in p.MODES])
        return rows

    p.LEFT,p.RIGHT = range(51,73,3),range(52,128,5)
    p.spatial = spatial
    p.IDS = list(range(p.L))
    inputs,panels,der,fees,shell,pair = p.geometry()
    A,anchor = p.equations(center,inputs,panels)
    duals = p.dual_fees(A,p.proposal(A),der,pair)
    info = p.close(duals,fees,shell,10)
    require(info["feedback"] < p.Q and info["supBound"] <= 2000, "no contraction")
    require(len(A)==2560 and p.L==171, "matrix")
    return dict(center=center,half_width_power=10,scale=p.Q,sup=info["supBound"],
                feedback=info["feedback"],anchor=anchor,
                modes=[[a,b,*v] for (_,a,b),v in
                       zip(p.MODES[:p.L],info["ratios"],strict=True)])


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--check"]), "usage [--check]")
    old = json.loads(Path("wave.json").read_bytes()) if sys.argv[1:] else None
    wave = compute()
    if sys.argv[1:]:
        require(wave==old,"wave drift")
        print("Rebuilt 171 spatial intervals")
    else:
        print(json.dumps(wave,separators=(",",":")))
