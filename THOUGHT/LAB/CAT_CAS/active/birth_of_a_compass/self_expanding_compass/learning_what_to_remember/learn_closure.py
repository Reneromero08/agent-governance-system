"""Rehearse the reader's own experiments, preserving every self-predicted explanation.

FRAME: bridge
CONSTRUCTION INPUTS: reopened policies, model-generated support alternatives, finite edit language
VERIFICATION INPUTS: post-fit virtual banks, then independently implemented checks after freeze
CARRIER: catalytic_tape
REPRO: python -B run_closure.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize uniqueness by studying the inherited sensor model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed noiseless anonymous devices with one binary answer per query
"""
from collections import defaultdict
from itertools import combinations,product
from functools import reduce
from operator import or_
from random import Random
from sys import argv
from evidence import source,seal,ident,check
from sensor_cold import TWENTY,twenty
from learn_sensors import compatible
from sensor_program import cost,act,predicted,traced
from closure_rules import search,decide
from write_memory import update


def replay(reader,n):
    # Never consult physical sensors, stored tables or previous scores.
    buckets = defaultdict(list)
    virtual = 0
    for law,s in product(reader[20][:2],range(1,1<<n)):
        ask,log = traced(n,lambda q:predicted(law,s,q),cost(n))
        out = act(n,reader[20],ask)
        virtual += len(log)
        buckets[tuple(log.items())].append((law,s,out))
    missed = []
    for log,items in buckets.items():
        if items[0][2] is None and compatible(reader[19],[(log,s) for _,s,_ in items]):
            missed.append([log,items])
    return list(buckets.items()),missed,virtual


def prompts(n,sizes,rng=None):
    questions = range(1,(1<<n)-1)
    for m in sizes:
        if rng is None:
            yield from combinations(questions,m)
        else:
            for _ in range(40):
                yield tuple(rng.sample(questions,m))


def census(n,laws,plans):
    rows = []
    ops = 0
    for tests in plans:
        groups = defaultdict(set)
        for law,a in product(laws,range(1,1<<n)):
            word = tuple(predicted(law,a,q) for q in tests)
            groups[word].add(a)
            ops += len(tests)
        for y in product(range(2),repeat=len(tests)):
            family = groups[y]
            rows.append((list(zip(tests,y,strict=True)),reduce(or_,family,0),min(2,len(family))))
    return rows,ops


def validate(reader):
    audits = []
    for n in (5,6):
        scenarios,missed,work = replay(reader,n)
        gained = wrong = lost = 0
        for log,items in scenarios:
            old = items[0][2]
            out,_,c = decide(reader,n,log)
            work += c
            possible = {s for _,s,_ in items}
            target = next(iter(possible)) if len(possible)==1 else None
            wrong += int(out!=target)
            lost += int(old is not None and out!=old)
            gained += int(old is None and out is not None)
        check(gained==len(missed)>0 and wrong==lost==0,'No safe gain')
        queries = prompts(n,(1,2,3,5),Random(804204+n))
        other,calls = census(n,reader[20][:2],queries)
        work += calls
        for log,top,k in other:
            out,_,c = decide(reader,n,log)
            work += c
            check(out==(top if k==1 else None),'Unrelated question failed')
        audits.append([n,len(scenarios),gained,len(other),work,ident(other)])
    return audits


def main(mode):
    net,reader = twenty()
    scenarios,missed,calls = replay(reader,4)
    check(missed,'No self-detected missed certificate')
    studies = []
    code = []
    for law in reader[20][:2]:
        # Generate every transcript of up to three distinct probes
        # on three names, including replies no model can produce.
        tasks,costs = census(3,[law],prompts(3,(0,1,2,3)))
        rule,log = search(law,3,tasks)
        code.extend(rule)
        studies.append(dict(law=law,virtual=costs,log=log,tasks=ident(tasks),traces=len(tasks)))
    audits = validate(reader+[code])
    print('self-detected',len(missed),'code',code,'validation',audits,flush=True)
    inputs = source('CLOSURE_PLAN.md','closure_rules.py','learn_closure.py',
                    'learn_sensors.py','sensor_program.py','write_memory.py','merge_language.py')
    event = dict(code=code,previous=ident(reader),virtual=calls,simulation=scenarios,
                 wasted=missed,studies=studies,checks=audits,inputs=inputs)
    seal('discover21.holo',mode,update(net,reader,event,21,TWENTY,mode))


if __name__=='__main__':
    main(argv[1])
