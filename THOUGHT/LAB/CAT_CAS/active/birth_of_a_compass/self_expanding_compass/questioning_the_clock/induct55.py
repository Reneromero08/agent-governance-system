"""Learn how to contest an early guess from the later signs it has already bought.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run55.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to reconsider an inherited rule and compress competing explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
from collections import Counter
from math import gcd
from pathlib import Path
from random import Random
import json

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here),str(here.parent/"learning_when_to_look"),
                str(here.parent/"generating_challengers")]
from laws55 import restore,mass,compare,encode,proposals,require
from induct53 import costs,packed
from lags54 import Lags


def prefix(events,ms,level,work):
    # Recover an early consistent clock with the old direct support threshold.
    # Do not ask which clock the old reader actually nominated or whether it won.
    bits = packed(events)
    work["pack"] += len(events)
    for d in range(1,57):
        if any(not b for p,b in costs(bits,d,work)[1]):
            return
    lags = Lags(level,work)
    bits = [0,0]
    for i,(t,x) in enumerate(events[:-level],1):
        lags.add(t,x)
        bits[int(x<0)] |= 1<<t
        work["pack"] += 2*(1+t//64)+2
        for d,p in lags.nominations():
            if dict(costs(bits,d,work)[1])[p]<=1:
                law = restore(events[:i],d,p,ms,work)
                if law:
                    return i,law
            lags.retire(d,p)


def conditional(head,tail,d,p,ms,work):
    # Bits of evidence relative to a fair coin on the withheld tail. Exact
    # integer floor. A contradiction costs the whole tail (censored loss).
    law = restore(head,d,p,ms,work)
    require(law)
    n,a = law.occupied,law.alive
    for t,x in tail:
        if not law.add(t,x):
            return -len(tail)
    work["score"] += 9
    bits = law.alive.bit_length()-a.bit_length()
    bits -= int(law.alive<<max(0,-bits) < a<<max(0,bits))
    return max(-len(tail),len(tail)+n-law.occupied+bits)


def lessons(records,ms,level,work):
    rng = Random(553695)
    grammar = [(a,b) for a in range(1,16) for b in range(1,16) if a!=b and gcd(a,b)==1]
    for j,events in enumerate(records):
        r = prefix(events,ms,level,work)
        if not r:
            continue
        k,anchor = r
        head,tail = events[:k],events[k:]
        scrambled = [x for t,x in tail]
        rng.shuffle(scrambled)
        null = [(t,y) for (t,x),y in zip(tail,scrambled,strict=True)]
        work["shuffle"] += len(tail)*3
        bits = packed(head)
        def score(law):
            return [conditional(head,T,law.d,law.p,ms,work) for T in (tail,null)]
        base = score(anchor)
        choices = []
        for d,p in proposals(anchor.d,anchor.p,grammar,work):
            if dict(costs(bits,d,work)[1])[p]>1:
                continue
            law = restore(head,d,p,ms,work)
            if law is None or compare(mass(law),mass(anchor),0,work)<=0:
                continue
            g = gcd(anchor.d,d)
            work["reduce"] += 6
            choices.append(((d//g,anchor.d//g),d,p,mass(law),score(law)))
        yield j,k,(anchor.d,anchor.p),mass(anchor),base,choices


def fit(records,grammar):
    ms,level = grammar
    work = Counter()
    logs = list(lessons(records,ms,level,work))
    # One vote per distinct chronology. Reject a ratio if equally many or
    # more histories favor it after destroying the order of the tail.
    def ballots(col):
        votes = Counter()
        for j,k,clock,weight,base,choices in logs:
            if j%2:
                continue
            best = base[col]
            win = None
            for code,d,p,m,scores in choices:
                work["vote"] += 3
                if scores[col]>best or (win and scores[col]==best and compare(m,win[1],0,work)>0):
                    win,best = (code,m),scores[col]
            if win:
                votes[win[0]] += 1
        return votes
    real,null = ballots(0),ballots(1)
    floor = max(1,max(null.values(),default=0))
    table = sorted(real,key=lambda code:(-real[code],code))
    ratios = [code for code in table if real[code]>floor][:11]
    require(ratios)
    # On the disjoint odd half, learn how much compression is needed to
    # earn a switch. Each tail contributes at most one signed unit.
    def vote(margin):
        gains = losses = dead = changed = 0
        for j,k,clock,weight,base,choices in logs:
            if not j%2:
                continue
            best = None
            for code,d,p,m,scores in choices:
                work["screen"] += len(ratios)
                if code in ratios and compare(m,weight,margin,work)>0:
                    order = 1 if best is None else compare(m,best[0],0,work)
                    if order>0 or (order==0 and (d,-p)<best[2]):
                        best = (m,scores[0],(d,-p))
            if best:
                changed += 1
                gains += best[1]>base[0]
                losses += best[1]<base[0]
                dead += best[1]<0<=base[0]
        return [gains-losses-dead,gains,losses,dead,changed]
    tables = [vote(k) for k in range(level+1)]
    margin = max(range(len(tables)),key=lambda i:(tables[i][0],-tables[i][2],-i))
    def ordered(data):
        return sorted(data.items())
    return dict(program=encode(ratios,margin),threshold=margin,selected=ratios,
                votes=ordered(real),null=ordered(null),tuning=tables,work=dict(work),
                alternatives=sum(bool(e[-1]) for e in logs),eligible=len(logs),certificates=logs)


if __name__=="__main__":
    print(json.dumps(fit(*json.load(sys.stdin))))
