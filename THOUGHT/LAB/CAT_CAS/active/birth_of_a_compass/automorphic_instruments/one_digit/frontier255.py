"""Optimize precision and angular channels in the finite, free log-frequency model.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh frontier255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations
from pathlib import Path
from math import isqrt

from flint import arb, ctx

from transfer252 import angle
from peel227 import lock,save,digest,encoded,need,mode

D = F(68**2,5)
E = F(95,10**7)
TOL = F(3,100)
CHANNELS = tuple(range(4,129,4))


@cache
def target_list():
    def prime(p):
        return all(p%i for i in range(2,isqrt(p)+1))
    ans = {a*a+b*b:(a,b) for a in range(2,isqrt(int(D))+1) for b in range(1,a)
           if 5<a*a+b*b<=D and prime(a*a+b*b)}
    need(sorted(ans)==[p for p in range(13,int(D)+1,4) if prime(p)],"Split directions")
    return dict(sorted(ans.items()))


@cache
def support():
    atoms = sorted({F(a*a+b*b,5) for a in range(2,69) for b in range(1,a)
                    if 5<a*a+b*b<=5*D})
    known,new = {F(1)},{F(1)}
    while new:
        more = set()
        for x in new:
            for y in atoms:
                if x*y>D:
                    break
                more.add(x*y)
        new = more-known
        known |= new
    need(len(known)==3288 and len(atoms)==1267,"Support count")
    return tuple(sorted(known))


def depth(risk):
    b = 0
    while risk>TOL*2**b:
        b += 1
    need(risk<=TOL*2**b and (b==0 or risk>TOL*2**(b-1)),"Depth")
    return b


def angles():
    # Unit is a lower bound on risk divided by E*p^2/2, not an
    # available angular mode (the odd signal vanishes at n=0).
    out = {}
    for p,z in target_list().items():
        rates = {}
        for n in CHANNELS:
            c,s = angle(z,n)
            need(c*c+s*s==1 and c and s and angle((2,1),n)[1],"Degenerate mode")
            rates[n] = depth(E*p*p/(2*abs(c)))
        floor = depth(E*p*p/2)
        winning = [n for n,b in rates.items() if b==floor]
        need(winning and min(rates.values())==floor,"No attaining channel")
        out[p] = dict(z=z,depths=rates,floor=floor,winners=winning)
    return out


def portfolio(data):
    mask = {n:sum(1<<i for i,row in enumerate(data.values()) if n in row["winners"])
            for n in CHANNELS}
    all_targets = (1<<len(data))-1
    counts = []
    for k in range(1,len(CHANNELS)+1):
        winners = []
        best = 0
        count = 0
        for subset in combinations(CHANNELS,k):
            value = 0
            for n in subset:
                value |= mask[n]
            count += 1
            best = max(best,value.bit_count())
            if value==all_targets:
                winners.append(subset)
        counts.append(dict(size=k,tried=count,covered=best,optimal=len(winners)))
        if winners:
            break
    # Independent cover obstruction. Branch on an uncovered target.
    @cache
    def complete(left,slots):
        if not left:
            return True
        if slots==0:
            return False
        i = min((i for i in range(len(data)) if left>>i&1),
                key=lambda i:sum(m>>i&1 for m in mask.values()))
        return any(complete(left&~m,slots-1) for m in mask.values() if m>>i&1)
    need(complete(all_targets,k) and not complete(all_targets,k-1),"Conflicting set cover")
    def score(n):
        depths = [r["depths"][n] for r in data.values()]
        return (max(depths),sum(depths),n)
    optimal = min(map(score,CHANNELS))
    return dict(counts=counts,winners=winners,required=sorted(set.intersection(*map(set,winners))),
                floor=sum(r["floor"] for r in data.values()),old=score(64),
                best=optimal,choices={p:min(set(row["winners"])&set(winners[0]))
                                      for p,row in data.items()})


def cutoff(p):
    # Symmetric short filters. k is the earliest peak index placing
    # a given demodulated cosine strictly in the negative half-plane.
    need(D<p**3,"Odd-power alias")
    lp = arb(p).log()
    known = {F(5),F(25),F(p,5)}
    need(known|{F(p)}<=set(support()),"Missing requested lines")
    ks = []
    for r in support():
        if r in known or r==p:
            continue
        if r in (1,p*p):
            ks.append((1,r))  # cos(pi) = -1 exactly
            continue
        delta = distance(r,p,lp)
        k = int((1/(2*delta)).ceil().unique_fmpz())
        need(2*(k-1)*delta<1 and 2*k*delta>1 and k*delta<1,"Notch sign")
        ks.append((k,r))
    k,r = max(ks)
    return dict(terms=len(ks),support_limit=sum(n for n,_ in ks),necessary=k,
                nearest=str(r),sites_upper=len(ks)+1,
                offsets=digest(encoded([i for i,_ in ks])))


@cache
def logr(r):
    return (arb(r.numerator)/r.denominator).log()


def distance(r,p,lp):
    # Distance from log_p(r) to an odd integer, with 0 < delta <= 1.
    # When r=p^2 the value is exactly 1.
    if r==p*p:
        return arb(1)
    return abs(logr(r)/lp-(1 if r<p*p else 3))


def run():
    ctx.prec,ctx.threads = 160,1
    rows = angles()
    port = portfolio(rows)
    for p,v in rows.items():
        v["span"] = cutoff(p)
    print(port["counts"],port["required"],port["floor"],port["old"],port["best"])
    print("Chosen",port["winners"][0])
    print("Maximum span",max((v["span"]["support_limit"],p) for p,v in rows.items()))
    return dict(rows=rows,menu=CHANNELS,portfolio=port,support=digest(encoded(list(map(str,support())))))


if __name__=="__main__":
    write = mode()
    data = run()
    pins = {"frontier255.py":digest(Path(__file__).read_bytes()),
            "transfer252.py":digest(lock("transfer252.py"))}
    save("frontier255.json",encoded(dict(inputs=pins,**data)),write)
