"""Blank possible zeros and project onto unoriented lines.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single-channel Picard direction from spatial translation and modular inversion
OFF-FRAME: occupied full-level Gaussian waves, registered order four, bounded degree and frequency search
"""
from base_t import *
def line(v):
    z=unrect(v)
    m=acb(z.real.mid(),z.imag.mid())
    err=abs(z-m)
    if not abs(m)>err:
        return None
    h=m/abs(m)
    d=[quant(h.real),quant(h.imag)]
    return [*d,up(err/abs(m)+abs(disk(d)-h))]
def lines(name):
    data=[get(name+str(i)) for i in range(7)]
    return [[line(x) for x in data[i][j+1]] for i,j in get("key")]
if __name__=="__main__":
    key=get("key")
    need(sorted(key)==[[i,j] for i in range(7) for j in range(-1,6)],"panel")
    p=lines("sum")
    record("directions",p)
    for tag,x in [("raw",lines("wave")),("combined",p)]:
        print(tag,sum(v is not None for row in x for v in row))
