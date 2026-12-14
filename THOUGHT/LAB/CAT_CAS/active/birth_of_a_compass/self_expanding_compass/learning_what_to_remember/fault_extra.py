"""Post-score audit. Reuse charged transcripts to test whether larger sets are already known.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_fault.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, identify the information cost of a corrupted observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one erroneous answer per run, fixed anonymous device, no repeated questions
"""
from collections import Counter
from sys import argv
from evidence import check,take,seal,source,ident
from closure_cold import twenty_one
from fault_audit import union
from sensor_control import flag
from meter import meter

PIN = '77172ce0598d14cdfb8de46e4323bed63d4f5a7720d59a098c1849ff091afaeb'


def main(mode):
    _,reader = twenty_one()
    trial = take('fault_tree.holo',PIN)
    check(ident(reader)==trial['weights'],'Wrong model')
    # Build the postprocessor from the questions and replies only.
    extended = {}
    leaves = []
    for trace,action,_ in trial['validation']['leaves']:
        answer,work = union(reader,5,trace)
        key = tuple(map(tuple,trace))
        check(key not in extended,'Duplicate trace')
        extended[key] = answer
        if not action and answer is not None:
            leaves.append([trace,answer,work])
    for trace,action,targets in trial['validation']['leaves']:
        new = extended[tuple(map(tuple,trace))]
        check(new==(targets[0] if len(targets)==1 else None),'Different family result')
        check(not action or new==action,'Lost decision')

    seen = set()
    rows = []
    totals = Counter()
    for s in range(1,32):
        for d in range(2):
            for j in range(-1,10):
                if j>=0 and j>=length:
                    break
                trace = []
                def oracle(i,_):
                    return flag(s,trace[i][0],d)^int(i==j)
                query,bill = meter(10,210029+s*100+20*d+j,10,oracle)
                node = trial['tree']
                while isinstance(node,list):
                    q = node[0]
                    trace.append((q,None))
                    i = len(trace)-1
                    z = query(i,0)
                    trace[i] = q,z
                    node = node[z+1]
                if j<0:
                    length = len(trace)
                receipt = bill()
                seen.add(tuple(trace))
                new = extended[tuple(trace)]
                check(new in (None,s) and (new==s or s.bit_count()>2),'Wrong support')
                totals['before'] += bool(node)
                totals['after'] += new is not None
                totals['paid'] += receipt['issued']
                if new is not None and not node:
                    totals['gain_clean' if j<0 else 'gain_flip'] += 1
                    check(s.bit_count()==3,'Unexpected gained size')
                rows.append((s,d,j,trace,node,new,receipt))
    check(seen==set(extended) and len(rows)==557 and totals['paid']==4759,'Different bills')
    print(len(leaves),dict(totals),flush=True)
    seal('fault_extra.holo',mode,dict(source=PIN,distinct=leaves,results=dict(totals),
           checks=ident(rows),code=source('fault_extra.py','fault_audit.py','sensor_control.py')))


if __name__=='__main__':
    main(argv[1])
