"""Acquire projected torus readings, seal their digest and grade later.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test a one-class operator identity on genuine Picard waves
OFF-FRAME: supplied automorphy, spectral interval and projected spatial access
"""
from hashlib import sha256
from pathlib import Path
import json
import sys
from flint import ctx
from sensor import grid,read,check,Q
from oracle import source


def run():
    ctx.prec,ctx.threads = 512,1
    sample = source()
    digest = sha256()
    rows = []
    for b in [(2,1),(2,-1),(3,2),(3,-2)]:
        for k in (1,2):
            data = [sample(b,z) for z in grid(b,k)]
            digest.update(json.dumps([b,k,data],separators=(",",":")).encode())
            for i in range(2):
                record = [v[i] for v in data]
                row = read(b,k,record)
                rows.append(dict(b=list(b),power=k,branch=1-2*i,**row))
    return dict(scale=Q,digest=digest.hexdigest(),rows=rows)


if __name__=="__main__":
    check(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    data = run()
    path = Path("return.json")
    if sys.argv[1:]:
        check(data==json.loads(path.read_bytes()),"projection drift")
    else:
        with path.open("x") as out:
            print(json.dumps(data,indent=1),file=out)
    print(data["digest"],len(data["rows"]))
