"""Induce a certificate for the cost of guaranteeing an answer.

FRAME: bridge
CONSTRUCTION INPUTS: inherited terminal test, possible worlds, binary transitions and arithmetic grammar
VERIFICATION INPUTS: pair counterexamples, literal enumeration and a separate proof of the fitted formula
CARRIER: catalytic_tape
REPRO: python -B run_capacity.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize when a desired guarantee has become impossible
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from functools import cache
from itertools import product
from evidence import check
from future_questions import ids,unique
from error_language import step

# The environment assumption remains supplied, as in the previous study.
MACHINE = (1,2,2,3,3,0)


def price_op(op,a,b):
    return (max(a,b),a,b,a+b,2*max(a,b))[op]


@cache
def prices(op,k):
    if not k:
        return (0,1,1,1)
    old = prices(op,k-1)
    return tuple(price_op(op,old[step(MACHINE,j,0)],old[step(MACHINE,j,1)]) for j in range(4))


def items(m,state):
    return tuple((1+i//2,i%2,int(bool((m.targets>>i)&1)),j)
                 for j,worlds in enumerate(state,1) for i in ids(worlds))


def key(program,world):
    s,d,t,_ = world
    flag,yes,no = program[:3]
    return flag*t,(0,d,s,s.bit_count(),2*s+d)[yes if t else no]


def partition(program,rows):
    bags = {}
    for row in rows:
        bags.setdefault(key(program,row),[]).append(row[-1])
    return tuple(tuple(v) for v in bags.values())


def aggregate(program,groups,k):
    within,across,recurrence = program[3:6]
    v = prices(recurrence,k)
    collect,combine = [(sum if op else max) for op in (within,across)]
    return combine(collect(v[j] for j in bag) for bag in groups) if groups else 0


def certificate(code,m,state,k):
    return aggregate(code,partition(code,items(m,state)),k)


def reject(code,m,state,k):
    return certificate(code,m,state,k)>1<<k


def witness(program,worlds,pairs):
    # Successful terminal pairs may draw at most one unit in total.
    keys = [key(program,x) for x in worlds]
    for i,j in pairs:
        if program[3 if keys[i]==keys[j] else 4]:
            return 'terminal',i,j
    # Both allowed bag operators are monotone and subadditive under
    # a binary split. Check the primitive scalar recurrence separately.
    op = program[5]
    for a,b in ((0,1),(1,0),(1,1)):
        if price_op(op,a,b)>a+b:
            return 'child',a,b
    return None


def discover(m,roots):
    worlds = items(m,(m.all,0,0))
    pairs = []
    for i in range(len(worlds)):
        for j in range(i):
            pair = (1<<i)|(1<<j)
            if unique(pair) or not pair&m.targets:
                pairs.append((i,j))
    examples = [items(m,s) for _,s,_ in roots]
    rejected,admitted = [],[]
    for keycode in product(range(2),range(5),range(5)):
        groups = None
        for ops in product(range(2),range(2),range(5)):
            code = keycode+ops
            failure = witness(code,worlds,pairs)
            if failure:
                rejected.append((code,failure))
                continue
            if groups is None:
                groups = [partition(code,rows) for rows in examples]
            loads = [aggregate(code,g,k) for g in groups for k in range(2,7)]
            objective = sum(v>(1<<(2+i%5)) for i,v in enumerate(loads)),sum(loads)
            admitted.append((objective,code))
    objective,choice = max(admitted,key=lambda x:x[0])
    check(objective[0]>0,'No certified deficiency on development')
    return choice,dict(value=objective,rejected=rejected,admitted=admitted,
                       pairs=len(pairs),worlds=len(worlds))
