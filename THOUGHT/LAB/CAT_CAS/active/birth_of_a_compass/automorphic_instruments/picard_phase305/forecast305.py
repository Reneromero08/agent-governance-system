"""Study 305. Use only the first two powers of the anchor.

FRAME: calibration
CARRIER: software_orbit
REPRO: python -B verify305.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer observable constraints from moments on phase orbits and Picard waves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration and held-out shells at the 18 Study 303 locations
OFF-FRAME: resolves candidate relations under a supplied observable grammar
"""
from pathlib import Path
import json
import numpy as np


def shell(a,b,e):
    def chain(x):
        v = [1.,x]
        for _ in range(2,e+1):
            v.append(x*v[-1]-v[-2])
        return v
    u,v = chain(a),chain(b)
    return np.array([(u[e-j]*v[j]+u[j]*v[e-j])/2 for j in range(e//2+1)])


def predict(row,meta):
    mu = row[0]["coeff"][0]
    vals = {tuple(k):v for k,v in zip(meta[1]["modes"],row[1]["coeff"],strict=True)}
    raw2 = vals[12,5]+1
    v = raw2 - mu*mu
    c = vals[13,0] - mu*mu
    eig,basis = np.linalg.eigh([[v,c],[c,v]])
    line = basis[:,0]
    valid = bool(abs(eig[0])<=1e-6 and eig[1]>1e-6 and v>0 and c<0)
    out = dict(mu=mu,v=v,c=c,eig=eig.tolist(),line=line.tolist(),valid=valid)
    if valid:
        gap = np.sqrt(eig[1]/2)
        out.update(gap=gap,roots=[mu-gap,mu+gap])
        # Conditional on the affine support. Candidate continuation with
        # the smallest symmetric support, plus a distinct moment match.
        for e in [3,4]:
            def at(d):
                return shell(mu+d,mu-d,e)
            out[str(e)] = dict(minimal=at(gap).tolist(),
                               rival=((at(0)+at(np.sqrt(2)*gap))/2).tolist(),
                               marginal=float(at(np.sqrt(v))[0]))
    return out


def run():
    low = json.loads(Path("low305.json").read_bytes())
    if [x["norm"] for x in low["grids"][0]] != [13,169] or len(low["rows"]) != 18:
        raise ValueError("bad request")
    return dict(forecasts=[predict(pair[0]["readings"],low["grids"][0])
                           for pair in low["rows"]])
