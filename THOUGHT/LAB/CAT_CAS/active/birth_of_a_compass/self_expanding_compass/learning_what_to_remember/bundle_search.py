"""Infer a reusable response law and compare decision policies on small devices.

FRAME: bridge
CONSTRUCTION INPUTS: archived replacement rule, response groupings and public development interventions
VERIFICATION INPUTS: fixture pairs, sealed physical interventions and all contributing alternatives
CARRIER: catalytic_tape
REPRO: python -B run_bundles.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use an old replacement rule to construct a higher-order sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrated switch banks and anonymous functional relations
"""
from collections import Counter
from itertools import product,combinations
from evidence import check,ident
from bundle_machine import connect,observe


def class_of(sample,case):
    return int(bool(sample.intersection(case)))+int(sample.issuperset(case))


def options():
    # Two disjoint nonempty groups built from four selectors. No output
    # or control column has a prescribed place in either group.
    return [(a,b) for a,b in product(range(1,16),repeat=2) if not a&b]


def induce(records,wire):
    plans = options()
    bins = {p:[set() for _ in range(3)] for p in plans}
    costs = Counter()
    readings = 0
    witnesses = {}
    for rig,admissible in records:
        for mask in range(1,(1<<rig.n)-1):
            chosen = {i for i in range(rig.n) if mask>>i&1}
            kind = class_of(chosen,admissible)
            for p in plans:
                config = connect(rig.n,rig.depth,chosen,p,wire)
                z = observe(config,rig.columns)
                bins[p][kind].add(z)
                readings += 1
                costs[p] += sum(len(lane) for lane in config[1])*len(rig.rows)
                witnesses.setdefault((p,kind,z),(rig.stamp,mask))
    valid = []
    for p,evidence in bins.items():
        if all(len(e)==1 for e in evidence) and evidence[0]!=evidence[2]:
            law = [next(iter(e)) for e in evidence]
            valid.append((costs[p],p,law))
    check(valid,'No predictive relation in the new language')
    _,program,table = min(valid)
    report = dict(attempts=len(plans),readings=readings,cells=sum(costs.values()),
                  alternatives=sorted(valid),witnesses=list(witnesses.items()))
    return list(program)+table,report


def cases(n):
    return [(i,) for i in range(n)]+list(combinations(range(n),2))


def ask_next(pending,law,scheme):
    population = Counter(x for case in pending for x in case)
    order,metric = divmod(scheme,4)
    def key(x):
        return ((x,),(-population[x],x),(population[x],x))[order]
    common = {x for x in population if population[x]==len(pending)}
    order = sorted(set(population)-common,key=key)
    first = law[1]==law[2]
    # Every candidate has one cut in a nested series of queries.
    # Compute a histogram of those cuts instead of rescanning each case.
    position = {j:i+1 for i,j in enumerate(order)}
    cuts = Counter((min if first else max)([position[x] for x in row if x in position]
                                           or [len(order)+1 if first else 0]) for row in pending)
    def score(k,a,b):
        return (abs(a-b),min(a,b),k,-k)[metric],k
    choices = []
    left = 0
    for k in range(len(order)+1):
        left += cuts[k]
        right = len(pending)-left
        size = k+(0 if first else len(common))
        if left and right and size:
            choices.append((score(k,left,right),k))
    check(choices,'No partition')
    k = min(choices)[1]
    return set(order[:k])|(set() if first else common)


def decide(n,cap,program,ask):
    operation,law,scheme = program[:2],program[2:5],program[5]
    pending = cases(n)
    history = []
    while len(pending)>1 and len(history)<cap:
        sample = ask_next(pending,law,scheme)
        check(0<len(sample)<n,'No informative query')
        bit = ask(sample,operation)
        rest = [c for c in pending if law[class_of(sample,c)]==bit]
        history.append([sorted(sample),bit,len(pending),len(rest)])
        if not 0<len(rest)<len(pending):
            return dict(trace=history,remaining=pending,choices=[],fault=True)
        pending = rest
    return dict(trace=history,remaining=pending,choices=sorted({x for row in pending for x in row}),
                fault=False)


def choose(model):
    # Replay all single and coupled supports under the inferred response law.
    law = model[2:]
    losses = []
    for scheme in range(12):
        counts,work,unfinished = [],0,0
        for n in (5,6,7,8):
            for case in cases(n):
                def simulation(sample,operation):
                    return law[class_of(sample,case)]
                plan = decide(n,n+2,model+[scheme],simulation)
                check(not plan['fault'] and case in plan['remaining'],'Model contradiction')
                unfinished += int(plan['remaining']!=[case])
                counts.append(len(plan['trace']))
                work += sum(len(a) for a,*_ in plan['trace'])
        losses.append([unfinished,max(counts),sum(counts),work])
    choice = min(range(12),key=lambda i:losses[i])
    return model+[choice],losses
