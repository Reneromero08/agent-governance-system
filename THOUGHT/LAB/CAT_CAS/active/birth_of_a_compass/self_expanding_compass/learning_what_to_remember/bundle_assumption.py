"""Post-score identification audit when the upper bound on linkage is dropped.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_bundles.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use an old replacement rule to construct a higher-order sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrated switch banks and anonymous functional relations
"""
from collections import Counter
from sys import argv
from evidence import check,take,source,seal
from bundle_cases import construct,limit
from bundle_machine import terminal

PACKET = 'b3cc3adea3e6a23e6e0336a6a91e2485536f27460ca006e7a09f56b0a935f81a'
RESULTS = 'a3fddac8ccc47f3811b3ccfdedb8780b644f4423224ec7a350138b7bd09663c0'


def satisfy(case,trace):
    return bool(case) and all(int(bool(case.intersection(group)))==v for group,v,*_ in trace)


def explain(n,trace):
    upper = set(range(n))
    positive = [upper.copy()]
    for group,v,*_ in trace:
        if v:
            positive.append(set(group))
        else:
            upper.difference_update(group)
    clauses = [s&upper for s in positive]
    check(all(clauses),'Inconsistent data')
    lower = set().union(*(s for s in clauses if len(s)==1))
    # In these traces all positive clauses are already hit by forced
    # names, so every intermediate set is feasible. Check that premise.
    check(satisfy(upper,trace) and satisfy(lower,trace),'Not a Boolean interval')
    for i in upper:
        check(satisfy(upper-{i},trace)==(i not in lower),'Incorrect bound')
    if n<=16:
        exact = sum(satisfy({j for j in range(n) if m>>j&1},trace)
                    for m in range(1,1<<n))
        check(exact==1<<len(upper-lower),'Enumeration disagrees')
    return lower,upper


def main(mode):
    frozen = take('bundle_choices.holo',PACKET)
    values = take('bundle_result.holo',RESULTS)
    check(values['packet']==PACKET,'Score mismatch')
    rows = []
    counts = Counter()
    for case,score in zip(frozen['log'],values['rows'],strict=True):
        task = case['task']
        check(task==score['task'],'Different panel')
        rig = construct(task)
        n,style,seed,k,*_ = task
        for name in ('learned','halve'):
            plan = case['runs'][name]['plan']
            low,high = explain(n,plan['trace'])
            actual = set(score['family'])
            check(low<=actual<=high and low==set(plan['choices']),'Different reconstruction')
            extra = high-low
            spare = limit(n)-len(plan['trace'])
            key = name+('_stress' if k==3 else '_primary')
            counts[key+'_certain'] += int(not extra)
            counts[key+'_room'] += int(bool(extra) and spare>0)
            counts[key+'_optional'] += len(extra)
            inquiry = None
            if extra:
                # New post-hoc diagnostic. Never alter the sealed answer.
                ask,bill = terminal(rig,([7,8],(0,1)),1,seed+1)
                response = ask(extra,[5,8])
                check(response==int(bool(actual-low)) and
                      all(set(g)!=extra for g,*_ in plan['trace']),'Test was not new')
                inquiry = dict(reply=response,bill=bill())
                counts[key+'_detected'] += response
            rows.append(dict(name=name,task=task,low=sorted(low),optional=sorted(extra),
                             compatible=1<<len(extra),spare=spare,check=inquiry))
    print(dict(counts),flush=True)
    seal('bundle_limits.holo',mode,dict(inputs=[PACKET,RESULTS],rows=rows,counts=dict(counts),
                                     source=source('bundle_assumption.py')))


if __name__=='__main__':
    main(argv[1])
