"""Enclose even coefficients without imposing the divisor envelope.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh probe280.py 0 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover the odd line from the even Fourier data and test exact rank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: resolves coefficient ratios at fixed spectral windows
"""
import sys
from math import isqrt
from pathlib import Path

import measure278 as ref
from infer279 import check, packed, pin

PR = ((2,1),(3,2),(4,1))
CAP = 150
FILES = (*ref.FILES,"PLAN280.md","probe280.py","infer279.py")


def norm(z):
    return z[0]**2+z[1]**2


def directions(p):
    return [(a,b) for a in range(2,12) for b in range(1,a) if norm(p)*(a*a+b*b)<=625]


def coordinates():
    targets = set()
    for a,b in PR:
        for u,v in directions((a,b)):
            for t in (b,-b):
                for lower,(x,y) in enumerate(((a*u-t*v,a*v+t*u),(a*u+t*v,a*v-t*u))):
                    if lower:
                        n = a*a+t*t
                        if x%n or y%n:
                            continue
                        x,y = x//n,y//n
                    targets.add(tuple(sorted((abs(x),abs(y)),reverse=True)))
    targets.discard((1,0))
    check(all(0<norm(z)<=625 for z in targets),"radius")
    return sorted(targets)


class PartnerGrid(ref.Grid):
    def __init__(self,*args):
        super().__init__(*args)
        self.sizes = [CAP*(1+isqrt(norm(z)-1)) for z in self.modes]
        self.sizes[0] = 1


def run(shard):
    pins = {p:pin(p) for p in FILES}
    grid,tail,targets = ref.Grid,ref.tail,ref.TARGETS
    def wider(h,m,g):
        return tail(h,m,g)*CAP/4
    result = []
    seq = ref.seeds()
    out = coordinates()
    try:
        ref.Grid,ref.tail,ref.TARGETS = PartnerGrid,wider,out
        for i in range(shard,76,3):
            row = ref.solve(i,seq[i])
            result.append(row)
            print(i,row["equations"],flush=True)
    finally:
        ref.Grid,ref.tail,ref.TARGETS = grid,tail,targets
    check((ref.Grid,ref.tail,ref.TARGETS)==(grid,tail,targets),"restore")
    check(pins=={p:pin(p) for p in FILES},"inputs changed")
    return dict(inputs=pins,scale=ref.SCALE,cap=CAP,targets=out,rows=result)


if __name__=="__main__":
    shard = int(sys.argv[1])
    check(shard in range(3) and sys.argv[2:] in (["--write"],["--check"]),"args")
    dest = Path(f"partner280_{shard}.json")
    data = packed(run(shard))
    if sys.argv[2]=="--write":
        with dest.open("xb") as f:
            f.write(data)
    check(data==dest.read_bytes(),"replay")
