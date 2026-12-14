"""Test the old sensor contract, infer multiple reply laws and synthesize probe masks.

FRAME: bridge
CONSTRUCTION INPUTS: reader 19, anonymous paid four-name observations, block-query grammar
VERIFICATION INPUTS: fresh development trials and post-freeze foreign switch banks
CARRIER: catalytic_tape
REPRO: python -B run_sensors.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change how to probe when the sensor model fails
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed noiseless anonymous devices with one binary answer per query
"""
from collections import defaultdict
from itertools import combinations,product
from sys import argv
from evidence import seal,check,ident,source
from merge_cold import IDS,reopen
from merge_language import permit
from bundle_search import class_of
from sensor_program import act,cost,indices,joint,predicted,traced
from sensor_lab import calibration,earlier,qualify
from write_memory import update


def compatible(rule,readings):
    # Reader 19 decides whether a transcript may stand for two
    # outcomes. A single offer with a constant tag and context.
    events = [(0,1,observation,answer,0,0,0) for observation,answer in readings]
    return all(permit(rule,[x],[y]) for x,y in combinations(events,2))


def diagnose(reader,rows):
    buckets = defaultdict(list)
    for d,s,table,_ in rows:
        ask,log = traced(4,table.__getitem__,cost(4))
        out = earlier(4,reader,ask)
        buckets[tuple(log.items())].append((d,s,out))
    witnesses = []
    for log,items in buckets.items():
        if (any(o is not None for _,_,o in items) and
            not compatible(reader[19],[(log,s) for _,s,_ in items])):
            witnesses.append([log,items])
    check(witnesses,'No conflict in the inherited observations')
    return witnesses


def discover(rows,previous):
    # Reuse the equality classes of reader 14. A model must
    # describe every repeat on a device, including larger supports.
    classes = defaultdict(set)
    for hardware,s,table,_ in rows:
        support = set(indices(s))
        for q,bit in table.items():
            tag = class_of(set(indices(q)),support)
            classes[hardware,tag].add(bit)
    pooled = [set().union(*(v for (d,c),v in classes.items() if c==j)) for j in range(3)]
    check(any(len(x)>1 for x in pooled),'Single law still adequate')
    laws = set()
    for device in {d for d,_ in classes}:
        possible = [m for m in range(8) if all(
            classes[device,c]=={m>>c&1} for c in range(3))]
        check(len(possible)==1,'Insufficient evidence for a device')
        laws.update(possible)
    check(len(laws)==2 and sum(v<<i for i,v in enumerate(previous[2:5])) in laws,
          'Cannot express this repair')
    return sorted(laws),[sorted(x) for x in pooled]


def synthesize(rule,laws):
    prefixes = []
    counts = []
    for depth in (1,2):
        plans = ([a,0,0] for a in range(4)) if depth==1 else product(range(4),repeat=3)
        for plan in plans:
            if compatible(rule,joint(laws,plan)):
                prefixes.append(list(plan))
        counts.append(len(prefixes))
        if prefixes:
            break
    check(prefixes,'No disambiguating experiment')
    # Once two blocks contain witnesses, the sibling guarantees
    # nonempty outside. Search both possible bit interpretations.
    witness,finish = [],[]
    for law in laws:
        choices = []
        for q,zero in product(range(8),range(2)):
            if all(p & (1<<(zero^predicted(law,p|4,q))) for p in (1,2,3)):
                choices.append(q+8*zero)
        witness.append(choices)
        # Block 1 is the known witnesses. Block 2 is everything else.
        finish.append([q+8*predicted(law,1,q) for q in range(4)
                       if predicted(law,1,q)!=predicted(law,3,q)])
    check(all(witness+finish),'No reliable terminal')
    return (laws+min(prefixes)+list(map(min,witness+finish)),
            dict(depth_counts=counts,plans=prefixes,pick=witness,final=finish))


def choose(partial,rows):
    costs = []
    for split in range(5):
        work = []
        for _,s,book,_ in rows:
            ask,log = traced(4,book.__getitem__,14)
            answer = act(4,partial+[split],ask)
            check(answer==s or (s.bit_count()>2 and answer is None),'Calibration miss')
            work.append(len(log))
        costs.append([max(work),sum(work),split])
    check(min(costs)[0]<=cost(4),'Too expensive')
    return partial+[min(costs)[-1]],costs


def main(mode):
    net,reader = reopen(19)
    rows = calibration()
    failures = diagnose(reader,rows)
    laws,conflict = discover(rows,reader[14])
    partial,search = synthesize(reader[19],laws)
    code,splits = choose(partial,rows)
    test = qualify(reader,code)
    print('conflicts',len(failures),conflict,'plans',search['depth_counts'],
          'code',code,'partition',splits,'development',test,flush=True)
    names = ('SENSOR_PLAN.md','sensor_program.py','sensor_lab.py','learn_sensors.py',
             'merge_language.py','bundle_search.py','meter.py','short_budget.py',
             'write_memory.py','merge_cold.py')
    event = dict(previous=ident(reader),code=code,conflicts=failures,pooled=conflict,
                 tables=rows,search=search,partition=splits,qualification=test,inputs=source(*names))
    seal('discover20.holo',mode,update(net,reader,event,20,IDS[19],mode))


if __name__=='__main__':
    main(argv[1])
