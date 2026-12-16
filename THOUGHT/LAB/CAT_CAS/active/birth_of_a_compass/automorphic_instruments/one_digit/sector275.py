"""Compare the frozen bank with controls and remove Fourier sectors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify275.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize a robust measurement code from the unresolved records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: changed mixing of the same spatial inputs under bounded error
"""
import random
import numpy as np
from grade275 import read, tally, ETA, ctx, need, save, mode, encoded
from invent275 import forecast, update


def controls(data,bank):
    n,words = forecast(data)
    need(n==719*76,"comparison count")
    legal = list(words)
    chosen = list(map(tuple,bank))
    def score(order):
        z,o,t = (1<<n)-1,0,0
        for p in order:
            z,o,t = update((z,o,t),words[p])
        def coverage(fail):
            bits = np.frombuffer(fail.to_bytes((n+7)//8,"little"),dtype=np.uint8)
            a = np.unpackbits(bits,bitorder="little")[:n].reshape(-1,76)
            return int((~a.any(axis=1)).sum())
        return [coverage(z),coverage(z|o|t)]
    def first(pool):
        used,order = set(),[]
        for p in pool:
            if not used.intersection(p):
                used.update(p)
                order.append(p)
                if len(order)==len(chosen):
                    return order
        raise ValueError("not enough disjoint settings")
    fixed = first(legal)
    stages = [score(chosen[:k]) for k in range(1,len(chosen)+1)]
    rng = random.Random(275)
    def shuffled(pool):
        # Sample without replacement by rejecting conflicts. Every draw
        # is uniform on the current legal choices, not on complete banks.
        seen = set()
        order = []
        for trial in range(10000):
            p = rng.choice(pool)
            if not seen.intersection(p):
                seen.update(p)
                order.append(p)
                if len(order)==len(chosen):
                    return order
        raise ValueError("stalled")
    def describe(trials):
        a = sorted(trials)
        m = len(a)//2
        return dict(min=a[0],median=(a[(len(a)-1)//2]+a[m])/2,max=a[-1],all719=a.count(719),runs=len(a))
    lower = {i for i,(_,a,_,j) in enumerate(data["taps"]) if a==3 and j>=0}
    only = [p for p in legal if set(p)<=lower]
    need(len(lower)==52 and all(p in only for p in chosen),"unexpected channel")
    matched = sorted(set(sum(bank,[])))
    # Enumerate all 11!! wirings of the exact same 12 inputs.
    def wire(ids):
        if not ids:
            yield []
            return
        for j in range(1,len(ids)):
            p = ids[0],ids[j]
            if p in words:
                for rest in wire(ids[1:j]+ids[j+1:]):
                    yield [p]+rest
    reties = [score(p)[1] for p in wire(matched)]
    return dict(fixed=fixed,fixed_coverage=score(fixed), stages=stages,
                random=describe([score(shuffled(legal))[1] for i in range(1000)]),
                lower=describe([score(shuffled(only))[1] for i in range(1000)]),
                rewire=describe(reties))


def ablate(data,bank,center):
    # A block holds the same q and h. Multiply by 13 to avoid division.
    # Propagate the l1 charge from the 13 original tap error intervals.
    groups = {}
    for i,(*key,j) in enumerate(data["taps"]):
        if j>=0 and key[1]==3:
            groups.setdefault(tuple(key),[]).append(i)
    need(len(groups)==4 and all(len(g)==13 for g in groups.values()),"residues")
    def transform(row):
        result = [0]*len(row)
        for g in groups.values():
            total = sum(row[k] for k in g)
            for k in g:
                result[k] = 13*row[k]-total if center else total
            need(sum(result[k] for k in g)==(0 if center else 13*total),"projection")
        return result
    new = dict(data,single=[transform(r) for r in data["single"]])
    r = tally(new,bank,radius=(24 if center else 13)*(ETA+2),diagnostic=True)
    return {k:r[k]["counts"] for k in ("old","transfer")}


def run():
    ctx.prec,ctx.threads = 192,1
    data,bank = read("taps"),read("design")["pairs"]
    out = controls(data,bank)
    out.update(mean_only=ablate(data,bank,False),centered=ablate(data,bank,True))
    print(out)
    return out


if __name__=="__main__":
    create = mode()
    save("sector275.json",encoded(run()),create)
