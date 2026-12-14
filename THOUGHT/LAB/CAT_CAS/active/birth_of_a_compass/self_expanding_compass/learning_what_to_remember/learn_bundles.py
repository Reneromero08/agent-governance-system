"""Detect observational aliases. Try regrouping channels before the inherited check.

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
from collections import defaultdict
from sys import argv
from evidence import check,source,ident,seal
from bundle_rig import Rig,prior_book
from bundle_machine import wiring,terminal
from bundle_search import induce,choose,decide
from guard_cold import thirteen,THIRTEEN
from write_memory import update


def diagnose():
    rows,logs = [],[]
    for n in (3,4):
        for link in ((),(0,1)):
            for depth in (1,2):
                seen = defaultdict(list)
                for j in range(n):
                    rig = Rig(n,2,depth,7021+n,j,link,'sum')
                    book = prior_book(rig)
                    seen[ident(book)].extend(rig.intervene())
                    # The development jig knows the response to each
                    # intervention. Group equal passive recordings before
                    # training. No such groups are supplied on deployment.
                    rows.append((rig,rig.intervene()[0]))
                    logs.append(dict(stamp=rig.stamp,book=book,future=rig.intervene()))
                check(any(len(set(js))>1 for js in seen.values()),'No old collision')
    groups = defaultdict(set)
    for rig,outcome in rows:
        groups[rig.stamp].add(outcome)
    return [(rig,groups[rig.stamp]) for rig,_ in rows],logs


def validate(model,wire):
    trials = []
    for n in (6,9,12):
        for i in range(n):
            rig = Rig(n,2,1+i%3,812331+i+20*n,i,(1,3),'sum')
            cap = 2*(n-1).bit_length()+1
            ask,bill = terminal(rig,wire,cap,991333+i)
            result = decide(n,cap,model,ask)
            live, = rig.intervene()
            actual = [j for j in range(n) if all(row[j]==row[live] for row in rig.rows)]
            check(not result['fault'] and result['remaining']==[tuple(actual)],
                  'Failed held-back development')
            trials.append(dict(n=n,trace=result,bill=bill(),actual=actual,fixture=rig.stamp))
    return trials


def learn(mode):
    net,code = thirteen()
    rows,failures = diagnose()
    wire = wiring(code)
    recipe,evidence = induce(rows,wire)
    model,losses = choose(recipe)
    print('found',model,evidence['alternatives'],losses,flush=True)
    validation = validate(model,wire)
    print('validated',len(validation),sum(len(x['trace']['trace']) for x in validation),flush=True)
    event = dict(previous=ident(code),code=model,projection=failures,search=evidence,wire=wire,
                 prediction='membership classes determine the next reply beyond binary panels',
                 scores=losses,validation=validation,source=source(
                      'learn_bundles.py','bundle_rig.py','bundle_machine.py','bundle_search.py'))
    packet = update(net,code,event,14,THIRTEEN,mode)
    seal('regroup.holo',mode,packet)


if __name__=='__main__':
    learn(argv[1])
