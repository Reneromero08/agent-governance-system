"""Recover the first 455 Fourier coefficients from an odd level-one spectral parameter.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reflect227.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from math import gcd
import json
from pathlib import Path

from flint import acb, arb, arb_mat, ctx

HERE = Path(__file__).resolve().parent
M, DEN, SMALL, LIMIT = 2048,64,26,455


def need(ok, why):
    if not ok:
        raise ArithmeticError(why)


def spectra():
    data = json.loads((HERE/"spectra227.json").read_text("ascii"))
    need(len(set(data))==len(data)==7 and all(len(s.split(".")[1])==185 for s in data),
         "Parameter manifest")
    return data


def parameter(s):
    r = arb(s)+arb(0,"1e-180")
    need(r>9 and r<20, "Spectral range")
    return r


def reduce_point(j):
    # Rational modular transformations preserve the sign of an odd level-one form.
    x,y,d = j,M//DEN,M
    while True:
        x -= ((2*x+d)//(2*d))*d
        z = x*x+y*y
        if z>=d*d:
            need(abs(2*x)<=d and 4*y*y>=3*d*d, "Outside the domain")
            return x,y,d
        x,y,d = -x*d,y*d,z
        g = gcd(x,y,d)
        x,y,d = x//g,y//g,d//g


def tail(n,y):
    # |a_n| <= 2n, sqrt(y) |K_ir(2 pi n y)| <= exp(-2 pi n y)/(2 sqrt(n)).
    u = (-2*arb.pi()*y).exp()
    return u**n*(n-(n-1)*u)/(1-u)**2


def radial(n,y,ir):
    z = 2*arb.pi()*n*y
    if z>150:
        return arb(0,(-z).exp())
    return y.sqrt()*acb(z).bessel_k(ir).real


def column(n,points,ir):
    vals = [arb(0)]
    for x,y in points:
        vals.append(radial(n,y,ir)*(2*n*x).sin_pi())
    # A sine on the M lattice has DFT coefficient -i M/2 at positive frequency.
    series = vals+[arb(0)]+[-a for a in reversed(vals[1:])]
    freq = acb.dft(series)
    return [-2*z.imag/M for z in freq[:LIMIT+1]]


def recover(s):
    ctx.prec = 640
    ctx.threads = 1
    ir = acb(0,parameter(s))
    y = arb(1)/DEN
    points = [(arb(x)/d,arb(v)/d) for x,v,d in map(reduce_point,range(1,M//2))]
    a = [None]+[column(n,points,ir) for n in range(1,SMALL+1)]
    d = [None]+[radial(m,y,ir) for m in range(1,LIMIT+1)]
    # Doubled sup bounds for both discarded parts after Fourier projection.
    def residual(m):
        bound = 2*(tail(SMALL+1,arb(3).sqrt()/2)+tail(M-m,y))
        return arb(0,bound)
    I = range(2,SMALL+1)
    lhs = arb_mat([[d[m]*(m==n)-a[n][m] for n in I] for m in I])
    rhs = arb_mat([[a[1][m]+residual(m)] for m in I])
    sol = lhs.solve(rhs)
    coeff = [arb(0),arb(1)]+[sol[m-2,0] for m in I]
    for m in (1,*range(SMALL+1,LIMIT+1)):
        value = sum(a[n][m]*coeff[n] for n in range(1,SMALL+1))+residual(m)
        if m==1:
            need(value.overlaps(d[1]),"Unused reflection equation")
        else:
            coeff.append(value/d[m])
    need(all(c.is_finite() and abs(c)<=2*n for n,c in enumerate(coeff)), "Growth")
    need(all(c.rad()<arb("1e-22") for c in coeff), "Indeterminate reflection")
    return coeff


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",required=True)
    parser.parse_args()
    for i,s in enumerate(spectra()):
        coeff = recover(s)
        print(i,"largest conditional radius",max(x.rad() for x in coeff).str(5),flush=True)
