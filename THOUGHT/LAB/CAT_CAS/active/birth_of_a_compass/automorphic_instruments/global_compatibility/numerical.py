"""Independent numerical cross-check using complex prime powers directly.

FRAME: calibration
CARRIER: software_orbit
REPRO: python -B numerical.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: theory and a constructive obstruction using Gaussian Hecke characters
OFF-FRAME: a finite observation map on Euler data, no spectral search
"""
from pathlib import Path
import json
import sys
import mpmath as mp
from witness import certificate, require

mp.mp.dps = 100
cert, inv = certificate()
rows = cert["ideals"]
primes = [mp.mpc(x,y) for x,y,p in rows]
a = [2*mp.cos(4*mp.arg(z)) for z in primes]


def mpq(x):
    return mp.mpf(x.numerator)/x.denominator


def denominator(n,s,h):
    def term(z,c,d):
        v = mp.exp(-1j*n*mp.arg(z)-s*mp.log(abs(z)))
        return (1-(c+d)*v+v*v)/(1-c*v+v*v)
    return mp.fprod(term(z,c,d) for z,c,d in zip(primes,a,h,strict=True))


def residual(h):
    out = []
    for k in range(1,4):
        u = denominator(8,2*k,h)-1
        out.extend([50000**k*r for r in [mp.re(denominator(0,2*k,h)-1),u.real,u.imag]])
    out.append(50000**4*mp.re(denominator(0,8,h)-1)-mp.mpf(cert["target"]))
    return mp.matrix(out)


def run():
    b = mp.matrix([[mpq(x) for x in row] for row in inv])
    h = mp.matrix(10,1)
    for _ in range(10):
        h -= b*residual(h)
    require(max(map(abs,residual(h)))<mp.mpf("1e-64"),"convergence")
    def ratio(n,s):
        return 1/denominator(n,s,h)
    panel = max(abs(ratio(n,s)-1) for s in [-4,-2,2,4,6] for n in [-8,0,8])
    require(panel<mp.mpf("1e-72"),"panel")
    diff = mp.re(ratio(0,-1)-ratio(0,3))
    lo,hi = cert["ratio_minus1_minus_ratio3_times_1e14"]
    require(lo<diff*10**14<hi,"exact enclosure")
    require(abs(ratio(0,8)-mp.mpf(cert["ratio_at_8"]))<mp.mpf("1e-72"),"forced point")
    require(all(abs(c+d)<2 for c,d in zip(a,h,strict=True)),"local bounds")
    # Unsampled conjugate pair. Intensity is automatically equal.
    u,v = ratio(8,1+1j),ratio(-8,1-1j)
    require(abs(u-mp.conj(v))<mp.mpf("1e-80") and abs(u-v)>mp.mpf("1e-12"),"phase")
    # A single altered factor alone is visible to the panel.
    single = abs(denominator(0,2,[h[0]]+[0]*9)-1)
    require(single>mp.mpf("1e-14"),"single edit")
    return dict(approximate_edits=[mp.nstr(d,36) for d in h],
                max_panel_error_below="1e-72",ratio_difference=mp.nstr(diff,16),
                single_edit_defect=mp.nstr(single,14),
                critical_ratio_8=[mp.nstr(x,18) for x in (u.real,u.imag)],
                critical_ratio_difference=mp.nstr(abs(u-v),16))


if __name__=="__main__":
    out = run()
    print(out["ratio_difference"],out["critical_ratio_difference"])
    raw = (json.dumps(out,indent=1,sort_keys=True)+"\n").encode()
    path = Path("numerical.json")
    if sys.argv[1:]==["--write"]:
        with path.open("xb") as f:
            f.write(raw)
    else:
        require(sys.argv[1:]==["--check"] and path.read_bytes()==raw,"replay")
