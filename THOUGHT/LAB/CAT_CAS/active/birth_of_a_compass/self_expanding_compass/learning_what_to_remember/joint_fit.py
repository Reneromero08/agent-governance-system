"""Fit the three repair instructions on new static banks made by the inherited reader.

FRAME: bridge
CONSTRUCTION INPUTS: earlier sensor machines and stored group policy, synthetic calibration generator
VERIFICATION INPUTS: exact static choices, hidden dynamics, independent separation checks
CARRIER: catalytic_tape
REPRO: python -B run_joint_moves.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise a coordinate model with experimentally invisible joint changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary observation systems, supplied group oracle and linear projection language
"""
from itertools import product
from random import Random
from build_query import response
from joint_changes import Table,refine


def practice(reader):
    rng = Random(353812037)
    items = []
    for i in range(48):
        n = rng.randrange(5,9)
        count = rng.randrange(1,n)
        choices = ((2,),(0,1,2,3),(3,),(0,1))[i%4]
        sensors = [(rng.randrange(1,1<<n),rng.choice(choices)) for _ in range(count)]
        # Complementing individual public output wires varies the coding.
        salt = rng.randrange(1<<count)
        items.append((n,sensors,salt))
    return items


def make(reader,item):
    n,sensors,salt = item
    outputs = [salt^sum(response(reader,s,d,x)<<i for i,(s,d) in enumerate(sensors))
               for x in range(1<<n)]
    return Table(n,outputs,list(range(1<<n)))


def fit(reader):
    training = practice(reader)
    machines = [make(reader,t) for t in training]
    def run(machine,code,trace=False):
        return refine(machine.n,code,reader[34],machine.group,machine.point,machine.challenge,trace)
    def score(code):
        values = [run(m,code) for m in machines]
        return [sum(len(v['rows']) for v in values),sum(v['bill'][2] for v in values),
                sum(sum(v['bill'][:2]) for v in values)]
    table = [(score(code),list(code)) for code in product(range(16),range(4),range(2))]
    best,code = min(table)
    examples = [run(m,code,True) for m in machines]
    base = score(None)
    print('repair',code,'scores',base,best,'ties',sum(s==best for s,_ in table),flush=True)
    return code,dict(training=training,table=table,examples=examples,base=base,best=best)
