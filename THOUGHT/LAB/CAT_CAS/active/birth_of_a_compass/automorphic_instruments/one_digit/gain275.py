"""Post-grade counterexample to robustness under unknown pre-mix gains.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh gain275.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize a robust measurement code from the unresolved records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: changed mixing of the same spatial inputs under bounded error
"""
from fractions import Fraction
from math import isqrt
from grade275 import read, response, add, ctx, E, T, need, mode, save, encoded


def profiles(data):
    m = add(data["single"][1],data["single"][3])
    p = data["single"][3]
    groups = []
    for h in (7,8):
        # Order each conjugate orbit by its residue.
        idx = [i for i,(y,a,_,j) in enumerate(data["taps"]) if h==y and a==3 and j>=0]
        need(len(idx)==26,"conjugate orbits")
        x,y = [[z[i] for i in idx] for z in (m,p)]
        xx,xy,yy = sum(u*u for u in x),sum(u*v for u,v in zip(x,y)),sum(v*v for v in y)
        scale = Fraction(xy,yy)
        # Relative L2 residual of the least-squares multiple. Descriptive
        # on the stored words only. The counterexample below uses balls.
        residual = Fraction(xx*yy-xy**2,xx*yy)
        groups.append(dict(y=h,indices=idx,scale_ppm=round(scale*10**6),
                           residual_ppb=isqrt(int(residual*10**18))))
    return m,p,groups


def run():
    ctx.prec,ctx.threads = 192,1
    data = read("taps")
    bank = read("design")["pairs"]+read("extend")["patch"]
    m,p,fit = profiles(data)
    ratio = round(Fraction(100*fit[0]["scale_ppm"],fit[1]["scale_ppm"]))
    need(ratio==123,"rounded relative gain")
    def upper(f):
        # A single, fixed relative gain in the mixed explanation. Input
        # errors can be zero. Keep the uncertainty of the rounded archive.
        changes = [v*(f if h==8 else 100) for v,(h,*_) in zip(m,data["taps"],strict=True)]
        x = response(changes,bank,2*max(100,f))
        y = response(p,bank,1)
        return [max(a[1]-b[0],b[1]-a[0]) for a,b in zip(x,y,strict=True)]
    aligned = upper(ratio)
    need(max(aligned)<2*E,"common clean transcript")
    out = dict(descriptive=fit,gain_percent=ratio,allowed=2*E,ticks=T,
               nominal_upper=upper(100),changed_upper=aligned)
    print([(r["scale_ppm"],r["residual_ppb"]) for r in fit],
          "relative gain",ratio,"percent, max difference at most",max(aligned)/T)
    return out


if __name__=="__main__":
    create = mode()
    save("gain275.json",encoded(run()),create)
