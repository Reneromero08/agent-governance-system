"""Induce executable selectors by substituting physical addresses in a witness.

FRAME: readout
OFF-FRAME: anonymous joint dispatcher tests learned from local measurements
CARRIER: catalytic_tape
REPRO: python3 -B audit_protocol_induction.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing whether a retained observation causes a second language expansion
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from random import Random
from recursive_protocol import pilots,reverse


def expand(rule):
    return rule['recipe']


def deploy(rule,read,compare):
    if rule is None:
        return None
    selected = {}
    bound = []
    for sign,i,allowed in expand(rule):
        if i not in selected:
            for j in range(8):
                if read(i,j) in allowed:
                    selected[i] = j
                    break
            else:
                return None
        bound.append((sign,i,selected[i]))
    return compare(bound)


def propose(bank,rng):
    n = rng.randint(2,4)
    order = rng.sample(range(4),n)
    values = [rng.choice(sorted(set(bank[i]))) for i in order]
    leaves = [((1,i,bank[i].index(h)),) for i,h in zip(order,values)]
    term = leaves[0]
    for k,v in enumerate(leaves[1:],1):
        ops = (term+v,term+reverse(v),term+v+reverse(term),
               term+v+reverse(term)+reverse(v))
        term = rng.choice([w for w in ops if len(w)+n-k-1<=4])
    return term


def acquire(devices):
    meta = dict(scores=[],best=0,interventions=[])
    banks = []
    for read,compare in devices:
        banks.append(pilots(read))
        for i in range(4):
            for j in range(8):
                if compare([(1,i,j)]) is not None:
                    return None,meta
    first = banks[0]
    check = devices[0][1]
    rng = Random(482399)
    tried = set()
    for _ in range(6400):
        w = propose(first,rng)
        if w in tried:
            continue
        tried.add(w)
        reply = check(w)
        meta['scores'].append(reply)
        if reply is not None:
            break
        if len(tried)==320:
            return None,meta
    else:
        return None,meta

    allowed = {}
    valid = True
    for station in sorted({i for s,i,j in w}):
        cut = check([t for t in w if t[1]!=station])
        observations = {}
        valid &= cut is None
        for address,h in enumerate(first[station]):
            replaced = [(s,i,address if i==station else j) for s,i,j in w]
            worked = check(replaced) is not None
            valid &= observations.setdefault(h,worked)==worked
        allowed[station] = sorted(h for h in observations if observations[h])
        valid &= bool(allowed[station])
        meta['interventions'].append([station,cut,sorted(observations.items())])
    if not valid or len(allowed)!=4:
        return None,meta
    rule = dict(recipe=[[s,i,allowed[i]] for s,i,j in w])
    meta['best'] = 1
    for api in devices[1:]:
        if deploy(rule,*api) is None:
            return None,meta
        meta['best'] += 1
    return rule,meta
