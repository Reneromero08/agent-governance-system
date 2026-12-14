"""Explore which old search options actually separate the retained collisions.

FRAME: readout
OFF-FRAME: post-test ablations on the same tables never enter fitting
CARRIER: catalytic_tape
REPRO: python -B run_path.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict the cost of rewriting an inherited question tree
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from sys import argv
from probe_history import load,check,ident,emit,source
from compose_probe import Instrument,planner
from path_cost import play
from recover_path import fifth,FIFTH
from prove_menu import TRIAL

TEST = 'ee9b575e51b7033e613a455d27b199386f4662a3c6c533d9a284210a96c2e73d'


def diagnose(mode):
    _,prior = fifth()
    known = load('test5.holo',TEST)
    family = load('development.holo',TRIAL)['scripts']
    script = prior[4][:4]
    output = []
    for result in known['records']:
        if not result['unresolved']:
            continue
        t,d = result['observations'],result['deadline']
        q = Instrument(t,True)
        unique = len(set(zip(*t,strict=True)))==q.n
        tests = []
        for rank,(_,option) in enumerate(family,1):
            changed = [j for j in range(4) if script[j]!=option[j]]
            if len(changed)>1 and option!=[1,1,0,2]:
                continue
            plan = planner(q,d,prior[:4],option,prior[3][1],True)
            s = plan['stats']
            if not changed:
                check(ident(plan['tree'])==result['parent'],'Did not replicate failed plan')
            if not s['miss']:
                bills = play(t,plan['tree'])
                check(max(bills)<=d and sum(bills)==s['cost'],'Invalid device')
            tests.append([rank,option,s['miss'],s['work'],s['cost'],ident(plan['tree'])])
        print(len(t),unique,[(a,b,c,e) for a,b,c,e,*_ in tests],flush=True)
        output.append(dict(width=len(t),unique=unique,depth=d,results=tests))
    emit('diagnosis5.holo',mode,dict(reader=FIFTH,trial=TEST,menu=TRIAL,tests=output,
                                      sources=source('diagnose_path.py','path_cost.py','compose_probe.py')))


if __name__=='__main__':
    diagnose(argv[1])
