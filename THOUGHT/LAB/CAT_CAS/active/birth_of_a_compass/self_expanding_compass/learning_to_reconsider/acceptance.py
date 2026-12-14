"""Learn which candidate signals can replace a reading in an inherited tree.

FRAME: bridge
CONSTRUCTION INPUTS: prior program, archived development tree, synthetic changes to its meter alphabet
VERIFICATION INPUTS: unseen sensor wirings and signed groups outside calibration
CARRIER: catalytic_tape
REPRO: python -B run_decoder.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise the rule for accepting evidence from inherited preparations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite symbolic meters and reversible relays
"""
from collections import Counter
from itertools import combinations,product
from random import Random
from archive import check,ident

# Program = a conjunction over two events. Existence of a witness vetoes
# the replacement. Each instruction tests equality (even) or difference
# (odd) of the same field of two events.
FIELDS = ('fixture','source','target','wanted','reported')


def programs():
    for n in (1,2):
        for fields in combinations(range(len(FIELDS)),n):
            for signs in product((0,1),repeat=n):
                yield [2*i+s for i,s in zip(fields,signs,strict=True)]


def samples(want,rows):
    return [(j,j//2,j%2,d,s) for j,(d,row) in enumerate(zip(want,rows,strict=True)) for s in row]


def accepts(rule,want,rows):
    events = samples(want,rows)
    for a,b in combinations(events,2):
        if all((a[q//2]!=b[q//2])==bool(q%2) for q in rule):
            return False
    return True


def dictionary(rule,want,rows):
    check(len(want)==len(rows) and all(rows),'Missing calibration inputs')
    if not accepts(rule,want,rows):
        return None
    # Independent deployment checks will flag any conflicting decoder.
    out = {}
    for *_,d,x in samples(want,rows):
        out.setdefault(x,d)
    return out


def families(n):
    values = [tuple(j for j in range(n) if mask>>j&1) for mask in range(1,1<<n)]
    return product(values,repeat=4)


def first_decoder(n,rows,routes):
    # Training supervisor: try every binary decoder. The only question is
    # whether every row can still take its own branch in the archived tree.
    for i,decode in enumerate(product((0,1),repeat=n),1):
        if all(decode[y]==branch for fixture,branch in routes for y in rows[fixture]):
            return decode,i
    return None,1<<n


def training(want,routes):
    programs_left = list(programs())
    history,truth = [],[]
    metrics = Counter()
    for n in (2,3):
        for rows in families(n):
            decode,calls = first_decoder(n,rows,routes)
            ok = decode is not None
            baseline = all(row==(w,) for row,w in zip(rows,want,strict=True))
            metrics['attempts'] += calls
            metrics['supports'] += 1
            metrics['usable'] += int(ok)
            metrics['legacy'] += int(baseline)
            metrics['unsafe'] += int(baseline and not ok)
            truth.append((rows,ok))
            current = programs_left[0] if history else None
            prediction = accepts(current,want,rows) if current is not None else baseline
            if prediction==ok:
                continue
            # Select the shortest remaining expression consistent with the
            # entire prefix. No inaccessible post-rejection cases train it.
            programs_left = [p for p in programs_left if
                             all(accepts(p,want,r)==v for r,v in truth)]
            check(programs_left,'No consistent veto in this language')
            history.append(dict(case=len(truth),rows=rows,approved=ok,decoder=decode,
                                old=current,new=programs_left[0],remaining=len(programs_left)))
    check(history and not metrics['unsafe'],'No safe revision sought')
    rule = programs_left[0]
    check(all(accepts(rule,want,r)==v for r,v in truth),'Inconsistent criterion')
    return rule,dict(metrics=dict(metrics),history=history,consistent=[p for p in programs_left if
                     all(accepts(p,want,r)==v for r,v in truth)],stream=ident(truth))


def validate(rule,want,routes):
    # Balanced mixture of unrestricted and sparse readings. Never fit here.
    rng = Random(938115)
    stats = Counter()
    for n in (4,5,6):
        for _ in range(256):
            rows = [tuple(rng.sample(range(n),rng.randint(1,2))) for j in range(4)]
            possible,calls = first_decoder(n,rows,routes)
            pred = dictionary(rule,want,rows)
            check((possible is None)==(pred is None),'Validation disagreement')
            stats['attempts'] += calls
            stats['cases'] += 1
            if pred is not None:
                check(all(pred[x]==v for j,v in routes for x in rows[j]),'Bad execution')
                stats['usable'] += 1
                stats['legacy'] += int(all(row==(w,) for row,w in zip(rows,want,strict=True)))
    check(stats['usable']>stats['legacy'],'No evidence for a write')
    return dict(stats)
