"""Translate an anonymous signature to unseen spatial measurements.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection partners and angular geometry without supplied pairings
OFF-FRAME: full Gaussian level, known norm dictionary, normalized Hecke laws, finite mixtures
"""
from codec import *

def infer(q,z,p):
    gaps=[abs(x[0]-mid(z).real) for x in q["squares"][choices.index(p)]]
    return min(range(len(angles)),key=gaps.__getitem__)

def solve(q,z):
    p=q["ask"]
    h=infer(q,z,p)
    n=angles[h]
    predicted=[]
    for row in q["sig"]:
        factors={s:decode(s,n,complex(*row[U.index(s)-1])) for s in bases}
        predicted.append([round(u*v,10) for a,b in edges for u in factors[a] for v in factors[b]])
    return dict(n=n,spatial=predicted,other=q["squares"][1-choices.index(p)][h])

if __name__=="__main__":
    protect(["requests","answers"],"forecasts")
    record("forecasts",[solve(q,z) for q,z in zip(get("requests"),get("answers"),strict=True)])
