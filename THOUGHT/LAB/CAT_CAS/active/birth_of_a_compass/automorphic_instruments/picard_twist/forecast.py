"""After identification, use the certified parent to predict one unseen complex value.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct finite arithmetic from the location of spatial reflection and a selected Euler factor
OFF-FRAME: full Gaussian parent, prime quadratic twists trivial on units, height and prime access
"""
from reader import *
import source
source.files=[("odd","even",2+1j)]
ctx.prec=256

def predict(l,val,two,fee):
    z=acb(0)
    for m in range(1,485):
        coef=arb(0)
        for w in source.reps(m):
            a,b=val(w)
            c=two if m==2 else a+b
            p=[int(w.real),int(w.imag)]
            coef+=c*(character(l,p) if l else 1)
        z+=coef*(acb(-7,-3)*arb(m).log()/2).exp()
    e=arb(0,fee.upper())
    return rect(z+acb(e,e))

def forecast():
    val,two=source.energy(0)
    fee=source.tail(val)[0]
    out=[]
    for row in get("decisions"):
        l=row["choice"]
        if l is None:
            out.append(None)
            continue
        v=predict(l,val,two,fee)
        other=predict(l[::-1],val,two,fee) if l[1] else None
        out.append(dict(prediction=v,conjugate=other))
    return dict(rows=out,base=predict(None,val,two,fee),tail=up(fee))

if __name__=="__main__":
    protect(["decisions","odd","even"],"forecast")
    record("forecast",forecast())
