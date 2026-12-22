"""Enclose an actual Dirichlet eigenvalue. The proposal is never trusted.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: Dirichlet spectral inclusion at the first frozen Study 301 location
OFF-FRAME: one existence proof, no search, optimization or new training data
"""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

from flint import arb, acb, arb_poly, arb_mat, ctx

N, ORDER, SCALE = 160, 72, 10**21
MODES = [(a,b) for a in range(2,31) for b in range(1,a) if a*a+b*b <= 900]
NORMS = [a*a+b*b for a,b in MODES]
PIN = "45e17186b56554600e08dbc54e856039c222cb23c4e0f90fba8e4c6da773ee03"


def require(test, reason):
    if not test:
        raise ValueError(reason)


def ball(x):
    return arb(x.numerator) / x.denominator


def up(x):
    return int((x*SCALE).upper().ceil().unique_fmpz())


def initial(m, r, c):
    q = 2*arb.pi()*arb(m).sqrt()
    scale = (arb.pi()*r/2).exp()
    t = acb(q*c)
    f = t.bessel_k(acb(0,r))
    g = t.bessel_k(acb(1,r))
    require(f.imag.contains(0), "K imaginary part")
    return q, f.real*scale, -q*g.real*scale


def radial(m, r, c):
    # Modified Bessel ODE in height, as in wall270.
    q, f, g = initial(m, r, c)
    u = [f,g]
    for n in range(ORDER-2):
        z = ((q*c)**2-r*r-n*n)*u[n]-(n+1)*(2*n+1)*c*u[n+1]
        if n >= 1:
            z += 2*q*q*c*u[n-1]
        if n >= 2:
            z += q*q*u[n-2]
        u.append(z/(c*c*(n+1)*(n+2)))
    return arb_poly(u)


def mass(r, coefficients):
    # Integrate x*K(x)^2 exactly by flux differences. y in [1,4].
    total = arb(0)
    for m, a in zip(NORMS, coefficients, strict=True):
        if m > 100:
            continue
        def flux(y):
            q, f, g = initial(m, r, y)
            return ((y*g)**2+(r*r-(q*y)**2)*f*f)/2
        # 1/x >= x/(4q)^2 throughout the slab.
        total += a*a*(flux(1)-flux(4))/(16*16*4*arb.pi()**2*m)
    require(total > 0, "empty trial")
    return total.sqrt()


def boundary(r, coefficients):
    angles = [arb.pi()*(2*i+1)/(2*N) for i in range(N)]
    grid = [(1+t.cos())/4 for t in angles]
    trig = [[(2*arb.pi()*a*u).sin() for a in range(31)] for u in grid]
    patches = [arb(j)/40 for j in range(29,40,2)]
    basis = [{m:radial(m,r,c) for m in sorted(set(NORMS))} for c in patches]
    require((arb.pi()*r/2).exp() < 10**46 and min(patches)-arb(1)/4 > arb(47)/100,
            "radial envelope")
    loss = 20*(len(MODES)+1)*arb(10**46)*10/(9*10**ORDER)
    values = arb_mat(N,N)
    peak, damage = arb(0), arb(0)
    for i,x in enumerate(grid):
        for j in range(i):
            h = (1-x*x-grid[j]**2).sqrt()
            k = min(range(6), key=lambda s:float(abs(h-patches[s])))
            z = h-patches[k]
            require(abs(z) <= arb(1)/40, "outside Taylor patch")
            row = basis[k]
            value = arb(0)
            for c,m,(a,b) in zip(coefficients,NORMS,MODES,strict=True):
                term = (trig[i][a]*trig[j][b]-trig[i][b]*trig[j][a])*row[m](z)
                value += c*term
                if (a,b) == (3,1):
                    perturb = term/10
            damage = damage.max(abs(h*(value+perturb))-loss)
            f = h*value + arb(0,loss.upper())
            values[i,j], values[j,i] = f, -f
            peak = peak.max(abs(f))
    require(damage > arb(1)/10000, "damaged trial not rejected")
    # Enclose the interpolant itself, including every nodal error.
    dct = arb_mat([[(2 if k else 1)*(k*t).cos()/N for t in angles] for k in range(N)])
    spectrum = dct*values*dct.transpose()
    l1 = sum(abs(c) for c in spectrum.entries())
    require(4*10*len(MODES)*10**46 < 10**52 and 2*N < 18**2, "ellipse bound")
    remainder = arb(19**2*10**52)/3**(N-1)
    return peak, damage, l1, remainder


def prove():
    ctx.prec, ctx.threads = 448, 1
    centers = Path("../picard_tail301/centers301.json").read_bytes()
    require(hashlib.sha256(centers).hexdigest() == PIN, "center file drift")
    center = Fraction(json.loads(centers)[0])
    raw = Path("trial.json").read_bytes()
    data = json.loads(raw)
    x = Fraction(data["r"])
    coeff = list(map(Fraction,data["coefficients"]))
    require(64 < x < 66 and len(coeff) == len(MODES) and coeff[0] == 1 and
            max(map(abs,coeff)) <= 10, "trial")
    r = ball(x)
    a = list(map(ball,coeff))
    norm = mass(r,a)
    peak, damage, l1, rem = boundary(r,a)
    wall = l1 + rem
    fee = wall/2
    require(norm > fee, "harmonic lift too large")
    err = (1+r*r)*fee/(norm-fee)
    require(err < 1, "outside local parameter range")
    distance = up(err/125)+up(ball(abs(x-center)))
    windows = [k for k in (7,8,9,10) if distance*10**k < SCALE]
    return dict(scale=SCALE, modes=len(a), nodes=N, order=ORDER, bits=ctx.prec,
                trial_sha256=hashlib.sha256(raw).hexdigest(), norm_lower=-up(-norm),
                peak=up(peak), damaged_lower=-up(-damage), interpolant=up(l1),
                continuum_extra=up(rem), wall=up(wall), lambda_error=up(err),
                offset=up(ball(abs(x-center))), center_distance=distance, windows=windows)


if __name__ == "__main__":
    require(sys.argv[1:] in ([],["--check"]), "usage [--check]")
    result = prove()
    print(json.dumps(result, indent=1))
    if sys.argv[1:]:
        require(result == json.loads(Path("result.json").read_bytes()), "result drift")
    require(7 in result["windows"], "occupancy unresolved")
