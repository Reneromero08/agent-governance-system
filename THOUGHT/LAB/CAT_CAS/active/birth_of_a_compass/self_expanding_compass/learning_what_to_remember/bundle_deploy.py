"""Seal all policy outputs before independent actions at previously linked switches.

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
from sys import argv
from evidence import check,ident,seal,source
from bundle_machine import terminal,wiring
from bundle_cases import schedules,construct,limit
from bundle_search import decide
from bundle_cold import fourteen,FOURTEEN

NAMES = ('learned','linear','halve','no_context')


def manual(n,cap,ask,mode):
    history = []
    found = set()
    unseen = set(range(n))
    cache = {}
    def test(xs):
        key = tuple(sorted(xs))
        if key in cache:
            return cache[key]
        z = ask(xs,[5,8])
        history.append([sorted(xs),z])
        cache[key] = z
        return z
    if mode=='linear':
        for i in range(n):
            if len(history)>=cap or len(found)==2:
                break
            if test({i}):
                found.add(i)
            unseen.remove(i)
        if len(found)==2:
            unseen.clear()
    else:
        group = sorted(unseen)
        while len(group)>1:
            k = len(group)//2
            if test(set(group[:k])):
                group = group[:k]
            else:
                group = group[k:]
        found.update(group)
        unseen -= found
        if test(unseen):
            group = sorted(unseen)
            while len(group)>1:
                k = len(group)//2
                if test(set(group[:k])):
                    group = group[:k]
                else:
                    group = group[k:]
            found.update(group)
        unseen.clear()
    return dict(trace=history,choices=sorted(found|unseen),fault=False)


def deploy(n,cap,ask,model,arm):
    if arm in ('linear','halve'):
        return manual(n,cap,ask,arm)
    if arm=='no_context':
        model = [model[0]&~4]+model[1:]
    return decide(n,cap,model,ask)


def main(mode):
    _,reader = fourteen()
    wire = wiring(reader[:-1])
    log = []
    for task in schedules():
        rig = construct(task)
        n,_,seed,*_ = task
        cap = limit(n)
        runs = {}
        for name in NAMES:
            ask,bill = terminal(rig,wire,cap,seed)
            answer = deploy(n,cap,ask,reader[-1],name)
            costs = bill()
            check(len(answer['trace'])==costs['tape']['issued']<=cap,'Wrong cost')
            runs[name] = dict(plan=answer,bill=costs)
        log.append(dict(task=task,stamp=rig.stamp,runs=runs))
    seal('bundle_choices.holo',mode,dict(model=FOURTEEN,log=log,source=source(
         'bundle_cases.py','bundle_machine.py','bundle_search.py','bundle_rig.py',
         'bundle_deploy.py','bundle_cold.py','BUNDLE_PLAN.md')))


if __name__=='__main__':
    main(argv[1])
