"""Plan every public branch in advance. Never start a challenge session here.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite
"""
from sys import argv
from journal import check,emit,ident,source
from check_costs import validate,oracle,check_floors
from trees import compile_tree
from public_suite import fixed,public_table,population,scrub,PINS,PUBLIC
from read_bound import reader,SECOND
from learn_again import FIRST
from bound_revision import development


def plan(mode):
    _,prior,law,code = reader()
    books = check_floors(law,32,4)
    development_reference = []
    for i,(t,d) in enumerate(development()):
        ref,calls = oracle(t,d)
        for tactic in ((0,0,0,0),code):
            result = compile_tree(t,d,prior,law,tactic)
            check(ref==result['bill'],'Development mismatch')
            validate(t,d,result)
        development_reference.append([i,ref,calls])
    geometries = {}
    templates = {}
    for task in population():
        pub = scrub(task.public_view())
        t,d = public_table(pub)
        key = ident([t,d])
        templates[ident(pub)] = key
        if key in geometries:
            continue
        ref,calls = oracle(t,d)
        choices = {}
        for name,formula,tactic in [('greedy',None,[0]*4),('plain',law,[0]*4),
                                   ('revised',law,code),('analytic',law,[3,0,0,0])]:
            candidate = compile_tree(t,d,prior,formula,tactic)
            paths = validate(t,d,candidate)
            if formula is not None:
                check(candidate['bill']==ref,'Challenge search mismatch')
            choices[name] = dict(plan=candidate,lengths=paths)
        geometries[key] = dict(table=t,d=d,optimal=ref,calls=calls,choices=choices,fixed=fixed(t,d))
        print(len(t),ref,[(name,o['plan']['bill'],o['plan']['meter']['work']) for name,o in choices.items()],
              geometries[key]['fixed'])
    check(len(templates)==3 and len(geometries)==2,'Changed public geometry')
    emit('plans.holo',mode,dict(templates=templates,geometries=geometries,parent=FIRST,reader=SECOND,
                                 public=PUBLIC,pins=PINS,books=books,dev=development_reference,
                                 sources=source('seal.py','trees.py','read_bound.py','public_suite.py',
                                                'check_costs.py','journal.py','native_store.py')))


if __name__=='__main__':
    plan(argv[1])
