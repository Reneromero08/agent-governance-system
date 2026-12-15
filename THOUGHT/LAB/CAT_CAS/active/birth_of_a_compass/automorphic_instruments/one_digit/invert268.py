"""Test odd angular inversion without reading a zero.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify268.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether indistinguishable finite waves extend to the odd Picard model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration on the frozen radius-68 family and 76 existing levels
OFF-FRAME: tests compatibility without identifying a physical state
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from flint import acb, arb, ctx

from boundary260 import coefficients_at_origin
from frame257 import ball
from grade254 import load, check
from judge267 import proposals
from sites262 import Frame
from atlas256 import angle
from double261 import E
from peel227 import encoded, digest, need, mode, save

DIALS = (F(1), F(33,32), F(9,8), F(5,4))
CUT = 2312
UNIT = 10**12
SCALE = 10**40
LIFT = 10**6


def down(x):
    return int(x.lower().floor().unique_fmpz())


def up(x):
    return int(x.upper().ceil().unique_fmpz())


def floor10(x):
    need(x > 0, "Log of unresolved interval")
    return down(x.log()/arb(10).log())


@lru_cache(maxsize=12000)
def k(m, y, r):
    # Only point arguments are passed to Arb. Increasing r decreases
    # K_ir(x) on 0 <= r <= x, by the Wronskian argument in STUDY268.
    x = 2*arb.pi()*arb(m).sqrt()*ball(y)
    z = acb(x).bessel_k(acb(0,ball(r)))
    if z.real.rel_accuracy_bits() < 70:
        with ctx.workprec(768):
            x = 2*arb.pi()*arb(m).sqrt()*ball(y)
            z = acb(x).bessel_k(acb(0,ball(r)))
    need(z.imag.contains(0) and z.real.is_finite(), "K enclosure")
    return z.real


def amplitude(m, y):
    return SCALE*(arb(m)/125)**32*ball(y)**65


def range_k(m, y, lo, hi):
    x = 2*arb.pi()*arb(m).sqrt()*ball(y)
    if ball(hi) <= x:
        low, high = k(m,y,hi), k(m,y,lo)
        need(low > 0 and high > 0, "Positive K")
        return low.union(high)
    # Shift the Fourier integral by i*d to avoid oscillatory cancellation.
    # No sign assumption in the oscillatory region.
    d = arb(1)
    bound = (-ball(lo)*d).exp()*(x*d.cos()).bessel_k(0)
    return arb(0,bound.upper())


def omitted(y):
    # Every possible integer norm above CUT, including nonsums of squares.
    # The first (partially included) shell is deliberately counted in full.
    h = 48
    need(h*h <= CUT < (h+1)**2 and F(4,5) <= y <= F(5,4), "Shell range")
    t = 2*arb.pi()*ball(y)
    first = ((2*h+1)*LIFT*(h+1)**70 * SCALE*ball(y)**65
             * (-h*t).exp() / 125**32)
    ratio = (arb(2*h+3)/(2*h+1))*(arb(h+2)/(h+1))**70*(-t).exp()
    need(ratio < 1, "Tail ratio")
    return first/(1-ratio)


def margin(c, y, lo, hi):
    window = (y,1/y) if y != 1 else (y,)
    parts = [ball(v)*amplitude(m,t)*range_k(m,t,lo,hi)
             for m,v in c.items() for t in window]
    a = sum(parts)
    tail = sum(omitted(t) for t in window)
    score = down(UNIT*(abs(a)-tail).lower()/(sum(map(abs,parts))+tail).upper())
    return dict(y=str(y), score=score, sign=1 if a>0 else -1 if a<0 else 0,
                lower=down(abs(a)*UNIT), tail=up(tail*UNIT),
                **({"orders":floor10(abs(a)/tail)} if score>0 else {}))


def select(c):
    rows = []
    def cover(lo,hi,depth):
        all_scores = [margin(c,t,lo,hi) for t in DIALS]
        chosen = max(all_scores,key=lambda x:x["score"])
        if chosen["score"]<=0 and depth<5:
            mid = (lo+hi)/2
            cover(lo,mid,depth+1)
            cover(mid,hi,depth+1)
        else:
            rows.append(dict(lo=str(lo),hi=str(hi),choice=chosen,
                             scores=[s["score"] for s in all_scores]))
    for j in range(28,51):
        cover(F(j),F(j+1),0)
    need(rows[0]["lo"]=="28" and rows[-1]["hi"]=="51" and
         all(a["hi"]==b["lo"] for a,b in zip(rows,rows[1:])), "Cover")
    return rows


def witnesses(c):
    f = Frame()
    ids,history = proposals(f)
    need(len(f.ps)==139 and min(f.ps)>CUT and len(ids)==92, "Outer")
    anchor = abs(angle((2,1),64)[1]/5)
    need(anchor > F(1,1000), "Anchor")
    # Frame.base is the Dirichlet series damped at 7. Unscale all
    # coefficients. Verify the *entire* allowed outer box fits the tail.
    for m,z in f.base.items():
        need(z.imag.contains(0), "Real direction")
        amp = (arb(m)/5)**3*(arb(m)/5).sqrt()
        if m<=CUT:
            need(m in c and (z.real*amp).contains(ball(c[m]).mid()), "Low coefficient")
        else:
            need((abs(z)+ball(E))*amp < LIFT*m**3, "Envelope")
    need(set(c)=={m for m in f.base if m<=CUT}, "Prefix")
    # Borrow the signed numerator words of all four opposite witnesses.
    # XOR the two outer payloads in place to locate differing coordinates.
    raw=load("off267.json")["columns"]
    outputs=[]
    for i in (7,8):
        need(len(history[i])==2, "Two waves")
        tape=bytearray()
        for vec,g in history[i]:
            need(len(vec)==len(f.ps) and max(map(abs,vec))<=UNIT, "Outer cube")
            tape.extend(b"".join(v.to_bytes(8,"big",signed=True) for v in vec))
            deltas = {n:ball(E*F(v,UNIT)) for n,v in zip(f.ps,vec,strict=True)}
            for j,tick in zip(ids,raw[i],strict=True):
                G,p = f.sensor(j)
                reading = abs(G+sum(v*p[n] for n,v in deltas.items())).log()+ball(g)
                need(abs(reading-arb(tick)/10**18)<=ball(E),"Common observations")
        borrowed = bytes(tape)
        span = len(tape)//2
        def turn():
            for b in range(span):
                tape[b] ^= tape[b+span]
        turn()
        difference = [a for a in range(len(f.ps)) if any(tape[8*a:8*a+8])]
        need(tape!=borrowed and difference and all(f.ps[a]>CUT for a in difference),"Prefix")
        far = min(f.ps[a] for a in difference)
        turn()
        need(bytes(tape)==borrowed,"Uncompute")
        outputs.append(dict(column=i,packet=digest(encoded(raw[i])),restored=digest(borrowed),
                            least_changed=far,differences=len(difference)))
    return outputs


def run():
    frozen=load("judge267.json")
    check(frozen["inputs"])
    ctx.prec,ctx.threads=288,1
    c={m:v for m,v in coefficients_at_origin()[0].items() if m<=CUT}
    records=witnesses(c)
    ctx.prec,ctx.threads=288,1
    choices=select(c)
    passed=[t for t in choices if t["choice"]["score"]>0]
    selected=[t["choice"] for t in passed]
    info=dict(covered=len(passed),cells=len(choices),witnesses=2*len(records),
              weak=min((t["score"] for t in selected),default=0),
              digits=min((t["orders"] for t in selected),default=0),
              dial=dict(Counter(t["y"] for t in selected)),
              low=len(c),fixed=sum(t["scores"][0]>0 for t in choices))
    return dict(setup=dict(dials=list(map(str,DIALS)),cut=CUT,scale=SCALE,ticks=UNIT,
                           envelope=LIFT),prefix={str(m):str(a) for m,a in c.items()},
                witnesses=records,cover=choices,summary=info)


if __name__=="__main__":
    data=run()
    print(data["summary"])
    save("invert268.json",encoded(data),mode())
