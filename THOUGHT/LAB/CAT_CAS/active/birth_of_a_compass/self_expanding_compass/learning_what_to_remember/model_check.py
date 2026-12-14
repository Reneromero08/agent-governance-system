"""Separate literal finite-domain audit of the inferred representation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes
"""
from random import Random
from evidence import ident,check
from unlabeled_meter import bit,bill
from error_language import interpret
from closure_rules import decide


def literal(n,log,allows):
    return {(d,s) for d in (0,1) for s in range(1,1<<n)
            if allows([i for i,(q,z) in enumerate(log) if bit(s,q,d)!=z])}


def expand(n,log,branches):
    # Reconstruct the family from a saved branch. Top constrains
    # the names. The corrected readings specify all remaining hits.
    full = (1<<n)-1
    out = set()
    for m,_,parts in branches:
        for d,evidence in enumerate(parts):
            if not evidence:
                continue
            upper = evidence[0]
            needed = []
            for i,(q,z) in enumerate(log):
                target = z^((m>>i)&1)
                if d and target:
                    needed.append(q)
                if not d and not target:
                    needed.append(q^full)
            a = upper
            while a:
                if all(a&c for c in needed):
                    out.add((d,a))
                a = (a-1)&upper
    return out


def qualify(reader):
    rng = Random(82109022)
    stats = [0,0,0,0,0]
    words = []
    for j in range(144):
        qs = rng.sample(range(1,63),(9,17,28,61)[j%4])
        s,d = rng.randrange(1,64),rng.randrange(2)
        changes = rng.sample(range(len(qs)),(0,1,1,1,2,6)[j%6])
        log,receipt = bill(6,qs,673031+j,s,d,changes)
        target = literal(6,log,lambda f:len(f)<=1)
        old = decide(reader,6,log)[0]
        proposed,families,work = interpret(reader,6,log)
        check(expand(6,log,families)==target,'Changed family')
        answers = {a for _,a in target}
        check(proposed==(next(iter(answers)) if len(answers)==1 else None),'Wrong certificate')
        if len(changes)<=1:
            check((d,s) in target and proposed in (None,s),'Fault unsound')
            stats[0] += old is not None and old!=s
            stats[1] += proposed==s
            stats[2] += 1
        stats[3] += work
        stats[4] += receipt['issued']
        words.append((log,receipt,sorted(target),proposed))
    check(stats[0]>0 and stats[1]>0,'No corrected failures or useful claims')
    return dict(stats=stats,digest=ident(words))
