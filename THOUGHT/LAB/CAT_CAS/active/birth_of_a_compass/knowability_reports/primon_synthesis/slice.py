"""Convert the archived 327-term trial at y=1 into plot weights. No inference.

FRAME: calibration
CARRIER: software_orbit
REPRO: python -B report.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthesize existing primon evidence and draw the archived trial
OFF-FRAME: retrospective editorial work with no new study or test
"""
from flint import arb, acb, ctx
import json
from pathlib import Path

ctx.prec=256
ctx.threads=1
root=Path(__file__).resolve().parent
a=root.parents[1]/"automorphic_instruments/picard_occupancy"
trial=json.loads((a/"trial.json").read_text())
r=arb(trial["r"])
modes=[(i,j) for i in range(2,31) for j in range(1,i) if i*i+j*j<=900]
out=[]
for (i,j),c in zip(modes,trial["coefficients"],strict=True):
    x=2*arb.pi()*arb(i*i+j*j).sqrt()
    val=acb(x).bessel_k(acb(0,r))* (arb.pi()*r/2).exp()*arb(c)
    if not val.imag.contains(0) or val.real.rad()>arb('1e-15'):
        raise ValueError((i,j,val))
    out.append([i,j,float(val.real.mid())])
(root/"slice.json").write_text(json.dumps(out,indent=1)+"\n")
