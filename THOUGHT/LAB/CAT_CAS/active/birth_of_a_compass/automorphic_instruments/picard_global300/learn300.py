"""Learn a least-cost line using only nine real numbers per anonymous case.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify300.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 carry a hidden relation across independent coordinate frames
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 64.30 <= r < 65.80
OFF-FRAME: numerical diagnostic of automorphic compatibility
"""
from pathlib import Path
import json
import numpy as np
from itertools import combinations


def unpack(q):
    base=np.diag(q[:3])
    real=base.copy()
    im=np.zeros_like(base)
    for k,(i,j) in enumerate(combinations(range(3),2)):
        real[i,j]=real[j,i]=(q[3+k]-q[i]-q[j])/2
        im[i,j]=(q[i]+q[j]-q[6+k])/2
        im[j,i]=-im[i,j]
    return base,real,real+1j*im


def predict(q):
    e=np.eye(3)
    probes=[*e]+[e[i]+c*e[j] for c in (1,1j) for i,j in combinations(range(3),2)]
    for kind,H in enumerate(unpack(q)):
        loss=max(abs(np.vdot(v,H@v)-y) for v,y in zip(probes,q,strict=True))/max(q)
        if loss<=1e-10:
            break
    else:
        raise ValueError("no model")
    val,vec=np.linalg.eigh(H)
    z=vec[:,0]
    proj=np.outer(z,z.conj())
    line=bool(abs(val[0])<1e-8*val[-1] and val[1]>1e-8*val[-1])
    return dict(model=kind,spectrum=val.tolist(),unique=line,loss=float(loss),
        H=[H.real.tolist(),H.imag.tolist()],P=[proj.real.tolist(),proj.imag.tolist()])


def run():
    data=json.loads(Path("packet300.json").read_bytes())
    if np.shape(data)!=(len(data),9):
        raise ValueError("only intensities")
    return dict(predictions=[predict(np.asarray(x)) for x in data])
