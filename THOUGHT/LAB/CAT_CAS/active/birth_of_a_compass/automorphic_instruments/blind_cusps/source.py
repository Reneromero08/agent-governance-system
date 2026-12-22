"""Analytic wave source from translated level-one lattice functions.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind transfer to holomorphic cusp forms
OFF-FRAME: theory with supplied leading cusp model, normalization and two candidate transports
"""
from flint import acb,arb

FORMS = {12:(0,0),16:(1,0),18:(0,1),20:(2,0),22:(1,1),26:(2,1)}
CHARS = ((1,0),(3,2),(7,2),(5,1),(5,-1),(13,1),(13,-1))
T = 10**14
X = 4096


def need(test,reason):
    if not test:
        raise ValueError(reason)


def family():
    return [(k,q,j) for k in FORMS for q,j in CHARS]


def table(q,j):
    if q==1:
        return [acb(1)]
    g = next(a for a in range(2,q) if len({pow(a,n,q) for n in range(q-1)})==q-1)
    row = [acb(0)]*q
    for n in range(q-1):
        row[pow(g,n,q)] = (acb(1),acb(0,1),acb(-1),acb(0,-1))[n*j%4]
    return row


def base(k,z):
    a,b = FORMS[k]
    v = z.modular_delta()
    if not a+b:
        return v
    u,w = z.elliptic_invariants()
    pi = arb.pi()
    return v*(3*u/(4*pi**4))**a*(27*w/(8*pi**6))**b


def source(case):
    k,q,j = case
    if q==1:
        return lambda z:base(k,z)
    shifts = [(arb(a)/q,c.conjugate()) for a,c in enumerate(table(q,j)) if a]
    norm = sum(c*acb(2*t).exp_pi_i() for t,c in shifts)
    need(abs(norm)>1,"character")
    def wave(z):
        return sum(c*base(k,z+t) for t,c in shifts)/norm
    return wave


def quant(v):
    r = int((v*T+arb(1)/2).floor().unique_fmpz())
    need(abs(v*T-r)<1,"tick")
    return r


def profile(case):
    wave = source(case)
    x = [arb(X)*2**j for j in range(3)]
    values = [wave(acb(0,y)) for y in x+[1/u for u in x]]
    return [X]+[quant(abs(z).log()) for z in values],values


def phase(z):
    v = z/abs(z)
    return [quant(v.real),quant(v.imag)]
