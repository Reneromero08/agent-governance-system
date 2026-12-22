"""Score fixed predictions with independently expanded Fourier series.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind transfer to holomorphic cusp forms
OFF-FRAME: theory with supplied leading cusp model, normalization and two candidate transports
"""
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import sys
from flint import acb,arb,ctx,fmpz_poly

from source import family,need,source

LIMIT = 1024
TICKS = 10**14
PIN = "38cf6871e945a0644309ddc1655ecc77514cb5be33c06c759241758369d1e166"


@cache
def expansion(k):
    # Build the discriminant from divisor sums rather than modular_delta.
    size = LIMIT+1
    p,r = [1]+[0]*LIMIT,[1]+[0]*LIMIT
    for d in range(1,size):
        for n in range(d,size,d):
            p[n] += 240*d**3
            r[n] -= 504*d**5
    E,G = fmpz_poly(p),fmpz_poly(r)
    diff = E.pow_trunc(3,size)-G.pow_trunc(2,size)
    base = fmpz_poly([int(c)//1728 for c in diff.coeffs()])
    need(base*1728==diff and base[1]==1,"normalization")
    a,b = [(x,y) for x in range(4) for y in range(2) if 4*x+6*y==k-12][0]
    coeff = base.mul_low(E.pow_trunc(a,size),size).mul_low(G.pow_trunc(b,size),size)
    need(all(abs(int(coeff[n]))<=n**14 for n in range(1,size)),"growth")
    return [int(coeff[n]) for n in range(size)]


def character(q,j):
    # Quartic generators are 2 in both moduli. Use the power-residue
    # definition with 2 mapping to +i before choosing orientation.
    if q==1:
        return [1]
    if j==2:
        squares = {n*n%q for n in range(1,q)}
        return [0]+[1 if a in squares else -1 for a in range(1,q)]
    d = (q-1)//4
    i = acb(0,j)
    signs = {1:1,q-1:-1,pow(2,d,q):i,(-pow(2,d,q))%q:-i}
    need(len(signs)==4,"quartic basis")
    return [0]+[signs[pow(n,d,q)] for n in range(1,q)]


def oracle(case):
    k,q,j = case
    chi = character(q,j)
    tau = sum(c*acb(arb(2*n)/q).exp_pi_i() for n,c in enumerate(chi))
    eps = (-1)**(k//2)*tau*tau/q
    coeff = [v*chi[n%q] for n,v in enumerate(expansion(k))]
    def wave(z):
        t = (acb(0,2*arb.pi())*z).exp()
        b = acb(0)
        for c in reversed(coeff):
            b = b*t+c
        a = abs(t)
        ratio = a*(1+arb(1)/(LIMIT+1))**14
        need(ratio<1,"tail convergence")
        rad = ((LIMIT+1)**14*a**(LIMIT+1)/(1-ratio)).upper()
        return b+acb(arb(0,rad),arb(0,rad))
    return eps,wave


def score(case,rec):
    k,q,j = case
    N,power,site = rec["first"]
    u,v,direct = rec["second"]
    eps,truth = oracle(case)
    phase = acb(u,v)/TICKS
    need((power,N)==(k,q*q) and 3<=site<6,"geometry")
    need(abs(phase-eps)<arb("3e-14") and [u,v]==rec["unit"],"phase")
    need(direct==int(j in (0,2)),"involution prediction")
    check = source(case)
    def evaluate(z):
        a = truth(z)
        b = check(z)
        need(a.overlaps(b) and abs(a-b)<abs(a)*arb("1e-23"),"independent wave")
        return a

    rows = []
    for x,y in ((arb(1)/3,arb(1)),(-arb(2)/5,arb(3)/4),(arb(3)/5,arb(7)/5)):
        z = acb(x,y)/q
        image = evaluate(-1/(N*z))
        dual = evaluate(-z.conjugate()).conjugate()
        orig = evaluate(z)
        factor = phase*(acb(0,-1)*arb(N).sqrt()*z)**power
        def residual(a):
            return abs(image-a)/abs(image)
        err = residual(factor*dual)
        plain = residual(factor*orig)
        flip = residual(-factor*dual)
        need(err<arb("1e-10") and flip>1,"dual or sign")
        if direct:
            need(plain<arb("1e-10"),"false separation")
        else:
            need(plain>arb("1e-10"),"unresolved direct")
        rows.append([int((err*10**16).upper().ceil().unique_fmpz()),
                     int((plain*10**16).lower().floor().unique_fmpz())])
    return dict(case=list(case),scale=N,site=site,phase=[u,v],direct=direct,bounds=rows)


def grade():
    ctx.prec,ctx.threads = 384,1
    raw = Path("predictions.json").read_bytes()
    need(sha256(raw).hexdigest()==PIN,"prediction drift")
    records = json.loads(raw)["records"]
    cases = family()
    need(len(set(cases))==len(cases)==42,"family")
    results = [score(c,r) for c,r in zip(cases,records,strict=True)]
    pairs = 0
    for n,(k,q,j) in enumerate(cases):
        if j==1:
            m = cases.index((k,q,-1))
            need(records[m]["logs"]==records[n]["logs"] and
                 records[m]["first"]==records[n]["first"] and
                 records[m]["unit"]!=records[n]["unit"],"intensity control")
            pairs += 1
    return dict(transcript=PIN,tick_denominator=10**16,pairs=pairs,rows=results)


if __name__=="__main__":
    need(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    report = grade()
    if sys.argv[1:]:
        need(report==json.loads(Path("results.json").read_bytes()),"score drift")
        print(len(report["rows"]),"records verified")
    else:
        with Path("results.json").open("x") as out:
            print(json.dumps(report,indent=1),file=out)
