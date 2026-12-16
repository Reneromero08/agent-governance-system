"""Exercise the runtime decoder with raw substitutions at every location.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify275.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize a robust measurement code from the unresolved records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: changed mixing of the same spatial inputs under bounded error
"""
from itertools import combinations
import numpy as np
from flint import arb
from grade275 import (T, E, S, ETA, add, response, read, ctx,
                      need, mode, save, encoded)


def record(u,v,j):
    # Two reversible additions on the borrowed input. Logs use ticks.
    tape = [u,v]
    tape[0] += tape[1]
    pos = tape[0]
    tape[0] -= 2*tape[1]
    neg = tape[0]
    tape[0] += tape[1]
    need(tape==[u,v], "tape")
    if not pos or not neg:
        return None
    def log(x):
        z = (arb(abs(x))/S).log()*T
        f = int(z.lower().floor().unique_fmpz())
        need(z-f<2,"rounding")
        return f
    x,y = log(pos),log(neg)
    bias = (101*j-453)*T
    f,r = (17*j+2)*T, (53-j)*T
    e = (-1)**j*(E//2-2)
    return [x+bias+f+e, y+f-e, y+bias+r-e, x+r+e]


def twice(logs):
    if logs is None or any(a is None for a in logs):
        return None
    a,b,c,d = logs
    return a-b-c+d


class Decoder:
    def __init__(self,singles,bank):
        boxes = [response(s,bank) for s in singles]
        self.lo = np.array([[2*(x[0]-E) for x in row] for row in boxes])
        self.hi = np.array([[2*(x[1]+E) for x in row] for row in boxes])

    def outside(self,logs,j):
        z = twice(logs)
        # Arbitrarily large replacements need never enter a machine word.
        if z is None or abs(z)>2**62:
            return np.ones(len(self.lo),dtype=bool)
        return (z<self.lo[:,j]) | (z>self.hi[:,j])

    def decode(self,records):
        need(len(records)==self.lo.shape[1],"record count")
        misses = np.stack([self.outside(t,j) for j,t in enumerate(records)])
        return np.flatnonzero(misses.sum(axis=0)<=1).tolist()


def challenge(rows,bank,mixtures):
    dec = Decoder(rows,bank)
    cases = [(i,None) for i in range(len(rows))]+list(mixtures)
    clean = 0
    by = [0]*6
    attacked = 0
    for k,(a,b) in enumerate(cases):
        wave = rows[a] if b is None else add(rows[a],rows[b])
        inputs = [(wave[i]+(-1)**(k+j)*(ETA-2),wave[l]+(-1)**k*(ETA-2))
                  for j,(i,l) in enumerate(bank)]
        raw = [record(x,y,j) for j,(x,y) in enumerate(inputs)]
        mismatch = np.stack([dec.outside(logs,j) for j,logs in enumerate(raw)])
        n = mismatch.sum(axis=0)
        need(n[a]==0 if b is None else n.min()>=3,"clean")
        need(dec.decode(raw)==np.flatnonzero(n<=1).tolist(),"decoder")
        clean += 1
        # Corrupt exactly one input to force a dark port. Each individual
        # log attack instead tries to land on a rival single's center.
        for j,(x,y) in enumerate(inputs):
            target = (a+1)%76 if b is None else int(n.argmin())
            want = int((dec.lo[target,j]+dec.hi[target,j])//2)
            delta = want-twice(raw[j])
            variants = [record(y,y,j),record(x,-x,j)]
            for f,sign in enumerate((1,-1,-1,1)):
                trial = raw[j].copy()
                trial[f] += sign*delta
                need(twice(trial)==want,"raw attack")
                variants.append(trial)
            for loc,t in enumerate(variants):
                changed = n-mismatch[j]+dec.outside(t,j)
                need(changed[a]<=1 if b is None else changed.min()>1,"false verdict")
                by[loc] += 1
                attacked += 1
            if k in (0,76):
                for extra in ([10**100,0,0,0],[None,0,0,0]):
                    ids = dec.decode(raw[:j]+[extra]+raw[j+1:])
                    need(a in ids if b is None else not ids,"unbounded")
    return dict(clean=clean,by_position=by,substitutions=attacked,
                extra_huge_or_missing=4*len(bank),false_verdicts=0)


def run():
    ctx.prec,ctx.threads = 192,1
    data = read("taps")
    first = read("design")["pairs"]
    full = first+read("extend")["patch"]
    out = dict(primary=challenge(data["single"],first,data["cases"]),
               after_repair=challenge(data["single"],full,combinations(range(76),2)))
    print(out)
    return out


if __name__=="__main__":
    create = mode()
    save("attack275.json",encoded(run()),create)
