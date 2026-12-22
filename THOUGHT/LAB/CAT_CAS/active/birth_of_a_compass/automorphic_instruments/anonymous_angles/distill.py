"""Expose exactly three observations per record. No key.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer shared angular recurrence and forecast withheld infinite Hecke waves on unfamiliar fields
OFF-FRAME: integer Dirichlet frequencies, bounded log coefficients and quadratic grammar, then a declared class-one model
"""
from common_a import *
guard(["gas","directions"],"minimal")
a=load("gas")
b=load("directions")
need(a["sigma"]==12 and a["error"]==1,"access")
save("minimal",dict(real_scale=a["scale"],unit_scale=b["scale"],
     rows=[[s[0],*r[:2]] for s,r in zip(a["samples"],b["values"],strict=True)]))
