"""Choose the registered assignment and use it on held-out points.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the missing local response, completion and channel matching from complex gas measurements
OFF-FRAME: bounded gamma and reflection search, entire prime erasure, scalar global transport, calibrated complex values
"""
from learn import *


def commit(data,bit):
    action=data["signs"].index(bit)
    rows=[r[action] for r in data["laws"]]
    need(len(set(r["left"] for r in rows))==len(rows),"pairing")
    return rows


def predict(law,z,v):
    k,p=law["k"],law["p"]
    phase=restore(law["phase"])
    A=list(map(restore,law["factor"]))
    X=(-z*R(p).log()).exp()
    B=poly(A,X)
    rev=poly([a.conjugate() for a in A],1/(p**k*X))
    g=G(z,law["e"],law["h"])/G(k-z,law["e"],law["h"])
    nofilter=v*g*((z-R(k)/2)*R(law["N"]).log()).exp()/phase
    def turn(w):
        return envelope(w.conjugate() if law["anti"] else w)
    return dict(parent=envelope(v/B),masked=turn(nofilter*rev/B),constant=turn(nofilter))


if __name__=="__main__":
    if sys.argv[1]=="commit":
        guard(["choices","bit"],"binding")
        save("binding",commit(load("choices"),load("bit")))
    else:
        guard(["binding","new"],"predictions")
        save("predictions",[[predict(law,z,read(v)) for z,v in zip(tests(),row,strict=True)]
                            for law,row in zip(load("binding"),load("new"),strict=True)])
