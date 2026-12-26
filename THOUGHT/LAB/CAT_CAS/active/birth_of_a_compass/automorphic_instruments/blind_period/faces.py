"""Alternating products on complementary faces. No key or population constraints.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the missing local response, completion and channel matching from complex gas measurements
OFF-FRAME: bounded gamma and reflection search, entire prime erasure, scalar global transport, calibrated complex values
"""
from cube_grid import *


def product(values,mask):
    pos=prod(values[m] for m in range(16) if not m&~mask and not m.bit_count()%2)
    neg=prod(values[m] for m in range(16) if not m&~mask and m.bit_count()%2)
    return pos/neg


def signals(row,axis):
    r=[read(v[axis])/read(v[axis+1]) for v in row]
    need(all(z.is_finite() and not z.contains(0) for z in r),"zero")
    return [[product(r[j::17],m) for m in [15,14,13,11,7,1,2,4,8]] for j in range(17)]


def result(series,modulus):
    def mark(z):
        return not (abs(z).contains(1) if modulus else z.contains(1))
    flags=[[mark(z) for z in row] for row in series]
    def who(v):
        return -1 if v[0] else prod(p for p,y in zip(PRIMES,v[1:5]) if y)
    anyhit=[any(x) for x in zip(*flags)]
    return dict(decision=who(anyhit),first=who(flags[0]),
                edge=prod(p for p,y in zip(PRIMES,anyhit[5:]) if y),
                rejected=sum(row[0] for row in flags),counts=[sum(s) for s in list(zip(*flags))[1:5]])


def classify(row):
    out={}
    for axis,label in [(0,"outer"),(2,"center")]:
        data=signals(row,axis)
        out[label]=result(data,False)
        out[label+"_modulus"]=result(data,True)
    return out


if __name__=="__main__":
    guard(["cube"],"decisions")
    save("decisions",[classify(row) for row in load("cube")])
