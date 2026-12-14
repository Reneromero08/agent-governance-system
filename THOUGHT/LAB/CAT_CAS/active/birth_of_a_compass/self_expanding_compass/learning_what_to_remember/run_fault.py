"""Replay the first finite boundary for one faulty reading, including both optimality checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_fault.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, identify the information cost of a corrupted observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one erroneous answer per run, fixed anonymous device, no repeated questions
"""
from sys import argv,flags
from resource import RUSAGE_SELF,getrusage
from time import monotonic
from evidence import check,seal,source,digest,ROOT,ident
from closure_cold import twenty_one,READER
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock
from fault_search import construct
from fault_bound import independent,distance,fixed
from fault_audit import validate

LAW = '4ee9db58eb236a9e1f131aa7157c07d767f1be97eee68bbf0f19a729042a295f'


def certify():
    path = ROOT/'FaultGeometry.lean'
    text = path.read_text()
    skeleton,lock = extract_locked_skeleton(text)
    check(digest(path.read_bytes())==LAW and skeleton.count('PROOF_SLOT:')==2
          and verify_repair_preserves_lock(skeleton,text)[0] and not
          verify_repair_preserves_lock(skeleton,text.replace('k : Nat','k : Bool'))[0],
          'Changed proof contract')
    goals = ['FaultGeometry.invariant','FaultGeometry.collision']
    record = proof(path,goals)
    check(record['status']=='lean_kernel_verified' and record['sha256']==LAW and
          record['dependencies']=={k:[] for k in goals},'Unverified invariant')
    print(record['dependencies'],flush=True)
    return dict(proof=record,lock=lock)


def main(mode):
    start = monotonic()
    _,reader = twenty_one()
    model = reader[20][:2]
    check(model==[4,6] and reader[-1]==[0,3,0,2,0,1,3,2],'Bad lineage')
    law = certify()
    controls = [distance(n) for n in (4,5)]
    check([x['distance'] for x in controls]==[2,4],'Adjacent threshold changed')
    table = fixed(5)
    tree,upper = construct(5,model,10)
    check(tree is not None,'No ten-query witness')
    replay = validate(reader,tree,table['positions'])
    print('upper',upper,'leaves',len(replay['leaves']),replay['stats'],replay['methods'],flush=True)
    bounds = []
    for t in (8,9):
        candidate,log = construct(5,model,t)
        check(candidate is None,'Lower bound failed')
        print('distinct',t,log,flush=True)
        bounds.append(log)
    simpler = independent(5,9)
    check(not simpler['possible'],'Competing tree with repeats')
    print('even with repeats',simpler,flush=True)
    sources = source('FAULT_PLAN.md','fault_search.py','fault_bound.py','fault_audit.py',
                     'closure_rules.py','sensor_program.py','meter.py','run_fault.py')
    seal('fault_tree.holo',mode,dict(controls=controls,construction=upper,
             cold=READER,weights=ident(reader),theorem=law,fixed=table,tree=tree,
             validation=replay,lower=bounds,second=simpler,inputs=sources))
    print('wall',round(monotonic()-start,2),'max_rss_kb',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    if flags.optimize or argv[1:] not in (['check'],['record']):
        raise SystemExit('Run python -B run_fault.py check with assertions')
    main(argv[1])
