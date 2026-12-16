"""Independent corner and interval check of every mixed versus single comparison.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify275.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize a robust measurement code from the unresolved records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: changed mixing of the same spatial inputs under bounded error
"""
from collections import Counter
from itertools import combinations, product
from fractions import Fraction
import json
from flint import arb, ctx
from peel227 import lock, need, save, mode, encoded

T = 10**12
E = 24*T//1000
S = 10**26
ETA = S//500000


def read(name):
    return json.loads(lock(name+"275.json"))


def interval(u,v,radius):
    # The two linear forms must each keep their sign on the entire box.
    # The absolute ratio is then fractional linear along every edge.
    margin = min(abs(u+v),abs(u-v))-2*radius
    if margin <= 0:
        return None
    values = [Fraction(abs(x+y),abs(x-y)) for x,y in
              product((u-radius,u+radius),(v-radius,v+radius))]
    def logticks(q):
        return (arb(q.numerator)/q.denominator).log()*T
    left = logticks(min(values))
    right = logticks(max(values))
    lo = int(left.lower().floor().unique_fmpz())
    hi = int(right.upper().ceil().unique_fmpz())
    need(left-lo<2 and hi-right<2, "wide enclosure")
    return lo,hi,margin


def response(words,pairs,radius=ETA+2):
    return [interval(words[i],words[j],radius) for i,j in pairs]


def add(a,b):
    return [x+y for x,y in zip(a,b,strict=True)]


def gap(a,b):
    return max(a[0]-b[1],b[0]-a[1])-2*E


def tally(inputs,pairs,radius=ETA+2,diagnostic=False):
    samples = inputs["single"]
    targets = set(map(tuple,inputs["cases"]))
    singles = [response(s,pairs,radius) for s in samples]
    # Diagnostic transforms can have permanent zero outputs. Such
    # settings earn no separation credit, even if the other label is finite.
    if not diagnostic:
        need(all(all(r) for r in singles), "singular single setting")
    margin = min((it[2] for s in singles for it in s if it),default=0)
    def counters():
        return [Counter(),Counter(),Counter(),None,[]]
    records = [counters(),counters()]
    for i,j in combinations(range(len(samples)),2):
        counts, distances, drops, weak, failures = slot = records[int((i,j) not in targets)]
        out = response(add(samples[i],samples[j]),pairs,radius)
        if not all(out):
            counts["dark"] += 1
            if not diagnostic:
                failures.append([i,j,"dark"])
                continue
        for it in out:
            if it:
                margin = min(margin,it[2])
        min_d = len(pairs)
        end = [True]*len(pairs)
        for idx,s in enumerate(singles):
            delta = [gap(a,b) if a and b else -10**30 for a,b in zip(out,s,strict=True)]
            d = sum(z>0 for z in delta)
            min_d = min(d,min_d)
            distances[d] += 1
            if d<=3:
                for n,z in enumerate(delta):
                    if d-int(z>0)<3:
                        end[n] = False
            third = sorted(delta,reverse=True)[2]
            if slot[3] is None or third < slot[3][0]:
                slot[3] = [third,i,j,idx,delta]
        counts["d"+str(min_d)] += 1
        counts["without_bad"] += int(min_d>=1)
        counts["robust"] += int(min_d>=3)
        for n,ok in enumerate(end):
            drops[n] += int(ok)
        if min_d<3:
            failures.append([i,j,min_d])
    def finish(r):
        counts, distances, drops, weak, failures = r
        return dict(counts=dict(counts),distance_hist={str(k):v for k,v in distances.items()},
                    without_setting=[drops[n] for n in range(len(pairs))],
                    weakest=weak, failures=failures[:16], failure_count=len(failures))
    return dict(old=finish(records[0]),transfer=finish(records[1]),minimum_port=margin)


def run():
    ctx.prec = 192
    ctx.threads = 1
    data,bank = read("taps"),read("design")
    need(data["scale"]==S and len(data["cases"])==719 and len(data["single"])==76,"population")
    pairs = bank["pairs"]
    need(len(set(sum(pairs,[])))==2*len(pairs),"shared fault support")
    out = tally(data,pairs)
    for name in ("old","transfer"):
        print(name,out[name]["counts"],out[name]["weakest"],out[name]["without_setting"])
    print("smallest absolute port margin",out["minimum_port"]/S)
    return dict(ticks=T, amplitude_scale=S, input_error=ETA, log_error=E//2,
                addresses=[[data["taps"][i],data["taps"][j]] for i,j in pairs],**out)


if __name__=="__main__":
    create=mode()
    save("grade275.json",encoded(run()),create)
