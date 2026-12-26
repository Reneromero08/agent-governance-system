"""Interval witnesses for the Epstein expansion and an independent heat trace.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from functools import lru_cache
from math import isqrt
from flint import acb as C, ctx
from design import BANK, HEIGHTS, EXTRA, R, cycle, eigen, check, count

# Enclose the cancellation inside Bessel K at large positive argument.
ctx.prec = 448
PI, HALF = R.pi(), R(1)/2


def real(q):
    return R(q.numerator)/q.denominator


def ball(r):
    return R(0, r.upper())


@lru_cache(None)
def constants(d, t):
    s = C(HALF, real(t))
    alpha = 2*PI/R(d).sqrt()
    gamma = s.gamma()
    phase = gamma*alpha**C(0, -real(t))/abs(gamma)
    return s, alpha, gamma, phase


def rotate(d, t):
    return constants(d, t)[3].conjugate()


@lru_cache(None)
def divisor(t, k):
    return sum((real(t)*(R(k)/(j*j)).log()).cos() for j in range(1, k+1) if k%j == 0)


def chowla(d, form, t):
    # Full lattice divided by two. Work in real Hardy coordinates.
    a, b, _ = form
    s, alpha, gamma, phase = constants(d, t)
    h = R(d).sqrt()/(2*a)
    if t:
        leading = 2*(phase*(2*s).zeta()*C(a)**(-s)).real
    else:
        leading = (R.const_euler()+(h/(4*PI)).log())/R(a).sqrt()
    total = R(0)
    for k in range(1, 25):
        z = 2*PI*h*k
        if z > 102:
            r = (-2*PI*h).exp()
            total += ball(k*r**k/(1-r)**2)
            break
        bessel = C(z).bessel_k(C(0, real(t)))
        check(0 in bessel.imag, "real Bessel")
        total += divisor(t, k)*(PI*k*b/a).cos()*bessel.real
    else:
        raise ValueError("Fourier remainder")
    return leading+4*PI.sqrt()/(R(a).sqrt()*abs(gamma))*total


def box(form, top):
    # One representative per opposite pair, by direct evaluation.
    a, b, c = form
    d = 4*a*c-b*b
    counts = {}
    radius = isqrt(4*c*top//d)
    for y in range(1+isqrt(4*a*top//d)):
        for x in range(-radius if y else 1, radius+1):
            k = a*x*x + b*x*y + c*y*y
            if k <= top:
                counts[k] = counts.get(k, 0)+1
    return counts


def theta(d, t, boxes, top):
    s, alpha, gamma, _ = constants(d, t)
    e = (-alpha).exp()
    tail = ball(2*e**(top+1)/(alpha*(1-e)))
    scale = alpha.sqrt()/abs(gamma)
    offset = (1/(s-1)-1/s).real/2
    values = {}
    for k in sorted(set().union(*boxes)):
        if k <= top:
            x = C(k*alpha)
            values[k] = 2*(x**(-s)*x.gamma_upper(s)).real
    return [(offset+sum(v*values[k] for k, v in table.items() if k <= top)+tail)*scale
            for table in boxes]


def characters(fs, partial):
    h = 2*len(fs)-1
    return [partial[0]+sum(eigen(h, k*j)*row for k, row in enumerate(partial[1:], 1))
            for j in range(1, len(fs))]


def measure(d, probe):
    fs = cycle(d)
    top = int((82*R(d).sqrt()/(2*PI)).floor().unique_fmpz())+1
    tables = [box(f, max(5, probe, top)) for f in fs]
    modes = []
    discrepancies = []
    for t in (0, *HEIGHTS, EXTRA):
        f = [chowla(d, form, t) for form in fs]
        g = theta(d, t, tables, top)
        gaps = [abs(x-y) for x, y in zip(f, g)]
        check(all(0 in w and w < R("1e-24") for w in gaps),
              ("summation mismatch", d, t, max(float(w.upper()) for w in gaps)))
        discrepancies.append(max(float(w.upper()) for w in gaps))
        modes.append(characters(fs, f))
    for p in (2, 5, probe):
        signed = [table.get(p, 0) for table in tables]
        check(signed == [count(f, p) for f in fs], ("prime", p))
        modes.append(characters(fs, signed))
    # center, t1, t2, t3, reserve t, then the three prime coefficients.
    columns = list(zip(*modes))
    check(all(0 in row[5]-eigen(2*len(fs)-1, k) for k, row in enumerate(columns, 1)),
          "mode at 2")
    check(all(0 in row[7]-int(d == BANK[0]) for row in columns), "forecast challenge")
    return columns, dict(d=d, modes=len(columns), heat_cut=top,
                         discrepancies=discrepancies,
                         t1_wrong_frame=sum(0 not in (row[1]*rotate(d, HEIGHTS[0])/
                             rotate(BANK[0], HEIGHTS[0])).imag for row in columns))
