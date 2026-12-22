"""Reflect the ordinary Mellin transform from the inferred spatial operator.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior
"""
from core import *
guard(["integral_right","mirrors"],"cross")
def law(m,data):
    k=m["k"]
    M=Mat([[R(x) for x in row] for row in m["matrix"]])
    times=[C(R(k)/2+R(3)/8,"1.25"),C(R(k)/2,".75"),C(R(k)+R("3.5"),".5")]
    out=[]
    r=radial(m["N"])/(2*R.pi())
    for s,row in zip(times,data,strict=True):
        f=((2*s-k)*r.log()).exp()*s.gamma()/(k-s).gamma()
        a=[f*C(*z) for z in row]
        out.append(dict(scalar=[pack(z) for z in a],mix=[pack(z) for z in spin(M,a)]))
    return out
save("cross",[law(m,v) for m,v in zip(load("mirrors"),load("integral_right"))])
