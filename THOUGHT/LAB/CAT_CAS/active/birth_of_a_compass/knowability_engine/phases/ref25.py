"""Independent prime truth for E25. Direct character evaluations and integer shells.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from functools import lru_cache
from units25 import dot,need
from waves25 import class_model,grid,R,character
from panel import raw


@lru_cache(None)
def lattice(d,p):
    counts=[raw(*f,p) for f in grid(d)]
    need(counts[0]%2==0,"units")
    counts[0]//=2
    # One representative per inverse pair, with both units counted.
    need(sum(counts) in (0,2),"unramified shell")
    return counts


@lru_cache(None)
def truth(g,j,p):
    d=int(g[1:])
    if g.startswith("Q"):
        z=character(d)(p)
        need(z.imag==0 and z.real.unique_fmpz() is not None,"quadratic sign")
        return R(z.real.unique_fmpz())
    n=lattice(d,p)
    t=class_model(d)[j-1]
    return (n[0]-dot(t,n[1:])/2)/2
