"""Learn when to challenge an earlier termination certificate before physical transfer.

FRAME: bridge
CONSTRUCTION INPUTS: previous overlap model and a general subset simulator
VERIFICATION INPUTS: passive calibration tables, untied intervention and independent set bounds
CARRIER: catalytic_tape
REPRO: python -B run_reopen.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find and repair unsupported termination in an inherited search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded membership measurements on passive synthetic switch panels
"""
from random import Random
from sys import argv
from evidence import check,source,ident,seal
from bundle_search import decide
from reconsider_stop import synthesize,select,simulate,search
from bundle_cold import fourteen,FOURTEEN
from write_memory import update


def validation(prior,edit):
    rng = Random(7761252)
    cases = []
    for n in (11,13,17,24):
        for k in (1,2,3,4,5,7):
            for _ in range(4):
                actual = sorted(rng.sample(range(n),k))
                meter = simulate(prior[2:5],actual)
                cap = 2*n
                previous = decide(n,cap,prior,meter)
                plan = search(n,cap,prior,edit,meter)
                check(plan['answer']==actual,'Invalid held-back claim')
                cases.append(dict(support=actual,n=n,reader=ident(plan),paid=len(plan['trace']),
                                  parent=previous['choices'],rounds=len(plan['passes'])))
    check(any(r['parent']!=r['support'] for r in cases),'No benefit')
    return cases


def main(mode):
    net,code = fourteen()
    prior = code[-1]
    rule,data = synthesize(prior)
    selected,losses = select(prior,rule)
    print('proposal',selected,data['optimum'],data['viable'],losses,flush=True)
    accepted = validation(prior,selected)
    print('held back',len(accepted),sum(x['parent']==x['support'] for x in accepted),
          max(x['rounds'] for x in accepted),flush=True)
    event = dict(previous=ident(code),code=selected,diagnosis=data,recovery=losses,
                 validation=accepted,prediction='no false closure on wider isolated supports',
                 sources=source('learn_stop.py','reconsider_stop.py','bundle_search.py'))
    seal('omission.holo',mode,update(net,code,event,15,FOURTEEN,mode))


if __name__=='__main__':
    main(argv[1])
