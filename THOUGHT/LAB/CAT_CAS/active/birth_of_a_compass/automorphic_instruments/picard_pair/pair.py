"""Combine separately enclosed parity channels on the same complex axis.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error pair.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired Hecke span over one certified Picard window
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window
"""
from math import comb, factorial
import json
from pathlib import Path
import sys
from flint import ctx, arb, acb

from even import M, pin, require, restrict
from mellin import Q, STEP, harmonic, multiplier, box, rect, floor

N = 24
EVEN = Path("even.json").resolve()
ODD = M/"count.json"
SIGNAL = M/"spatial.json"


def load_even():
    return json.loads(pin(EVEN,"5e136ef061810906f796893e191482452b111bd5b0a498d7dbc4dfd509cd7993"))


def envelope():
    width = arb(3)/5
    pi = arb.pi()
    require(pi>3 and width.cos()>arb(4)/5, "contour")
    # The first even index has length 1. The strip envelope and
    # quadrature truncation from the odd case would not apply.
    require((arb(3)/2)**7*(-arb("4.8")).exp()<arb(1)/2,"shell ratio")
    B = 2*1000*2**7*arb(10**46)
    norm = 2*B*(12*width).exp()*factorial(14)/arb("4.8")**15
    alias = 2*norm/((2*pi*width*STEP).exp()-1)
    require(arb(4).exp()>54,"grid endpoint")
    omitted = 2*B*54**14*arb(-324).exp()/5
    require(alias+omitted<arb("1e-24"),"alias or omitted heights")
    return arb("1e-24")


def bernstein(samples,zero,left):
    coeff = [zero]+[arb(0)]*N
    for u,w in samples:
        t = left*u
        c,s = t.cos(),t.sin()
        cycle = c,-s,-c,s
        v = w
        for j in range(N+1):
            coeff[j] += v*cycle[j%4]
            v *= u/(j+1)
    return [sum(coeff[k]*comb(i,k)/comb(N,k) for k in range(i+1)) for i in range(N+1)]


def run():
    ctx.prec,ctx.threads = 512,1
    restrict({EVEN,ODD,SIGNAL,M/"mellin.py",M/"rebuild.py"})
    pin(M/"mellin.py","385e4488a97c0f724866f6cd05a88c1ecde455d71fdb8252a9b92dc740ce6bd6")
    pin(M/"rebuild.py","3c369fd31886b0867ed53840c188e5258a8acd60a025a2c75b01dcb474cb3b5f")
    data = load_even()
    r = arb(data["center"])
    groups = {}
    for a,b,l,h in data["rows"]:
        n = a*a+b*b
        c = arb(l).union(arb(h))/data["scale"]
        copies = 1 if b==0 or a==b else 2
        angular = copies*(a**4-6*a*a*b*b+b**4)
        groups[n] = groups.get(n,arb(0))+c*angular
    require(groups[1]==1 and len(data["rows"])==208,"normalization")
    F = harmonic(r,groups)
    err = envelope()
    zero = F(arb(0))/STEP
    samples = []
    for j in range(1,4*STEP+1):
        u = arb(j)/STEP
        samples.append((u,2*F(u)/STEP))
    hi = samples[3][1]*STEP/2
    lo = F(-samples[3][0])
    require((hi-lo).contains(0) and not (hi+lo).contains(0),"even reflection")
    mass = sum(abs(w)*u**(N+1) for u,w in samples)
    ev = err+mass/factorial(N+1)
    es = err+mass/factorial(N)
    panels = [bernstein(samples,zero,i) for i in range(12)]
    s = acb(10,1)
    value = zero+sum(((s-1)*u).cosh()*w for u,w in samples)
    avg = (value+acb(arb(0,err.upper()),arb(0,err.upper())))/multiplier(s,r)

    # Combine only after the even reconstruction. Center and orientation
    # are fixed by the inherited spectral and Hecke certificates.
    odd = json.loads(pin(ODD,"ddeadd432575248dd312143a01f0029d39a12b3ee8da11d1251de646c9786810"))
    signal = json.loads(pin(SIGNAL,"9080bed57d3227a2e230dcf44c4c9a6d393bb8cd8458e2852b88760746b1412e"))
    require(odd["degree"]==N and odd["scale"]==signal["scale"]==Q,"odd scale")
    def interval(b):
        return arb(b[0]).union(arb(b[1]))/Q
    d = interval(signal["d"])
    z = acb(*map(interval,signal["gas"]))
    plus = avg-acb(0,1)*z
    minus = avg+acb(0,1)*z
    fee = ev+2*d*odd["value_error"]/Q
    slope = es+2*d*odd["slope_error"]/Q
    rows = []
    for left,(panel,prior) in enumerate(zip(panels,odd["rows"],strict=True)):
        require(prior["left"]==left,"panel")
        B = [2*d*interval(b) for b in prior["bernstein"]]
        rows.append(dict(even=list(map(box,panel)),odd=list(map(box,B))))
    return dict(scale=Q,degree=N,reflection=[box(lo),box(hi)],groups=len(groups),
                mean=rect(avg),plus=rect(plus),minus=rect(minus),
                value_error=-floor(-fee),slope_error=-floor(-slope),rows=rows)


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    old = json.loads(Path("pair.json").read_bytes()) if sys.argv[1:] else None
    result = run()
    if sys.argv[1:]:
        require(result==old,"pair drift")
        print("Parity envelopes reproduced")
    else:
        print(json.dumps(result,separators=(",",":")))
