"""Search for a missing partition using only button names and calibration.

FRAME: bridge
CONSTRUCTION INPUTS: public response columns, inherited instructions, anonymous calibration probes
VERIFICATION INPUTS: physical wires, actual paths and independent response classes after fitting
CARRIER: catalytic_tape
REPRO: python -B run_relay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compose reversible preparations at a certified observation limit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated relays with a supplied source coupling
"""
from collections import Counter
from functools import cache
from itertools import combinations,permutations,product
from random import Random

from archive import check,ident
from relay_meter import previous
from trees import compile_tree


def menu(t,op=None):
    columns,controls = [],[]
    for n in range(1,len(t)+1):
        for ids in combinations(range(len(t)),n):
            controls.append(('pool',ids))
            columns.append([int(any(pair)) for pair in zip(*(t[j] for j in ids),strict=True)])
    if op is not None:
        for a,b in permutations(range(len(t)),2):
            controls.append(('relay',(a,b)))
            columns.append([(op>>(2*x+y))&1 for x,y in zip(t[a],t[b],strict=True)])
    return columns,controls


def plan(t,d,prior,op=None):
    columns,_ = menu(t,op)
    return compile_tree(columns,d,*prior[:3])


def feature(reply):
    clean,rows = reply
    varies = any(len(row)>1 for row in rows)
    op = None if varies or not clean else sum(row[0]<<i for i,row in enumerate(rows))
    return 2*int(clean)+int(varies),op


def induce(names,probe,t,d,prior):
    # Use the actual public ambiguity as the objective, with no target bit function.
    tested,counts,first = {},Counter(),None
    for n in range(1,5):
        for word in product(names,repeat=n):
            if any(i==j for i,j in zip(word,word[1:])):
                continue
            c,op = feature(probe(word))
            counts[str((n,c,op))] += 1
            if op is None:
                continue
            if op not in tested:
                tested[op] = plan(t,d,prior,op)
            if first is None and tested[op]['status']=='ready':
                first = word,op
    if first is None:
        return None,dict(counts=dict(counts))
    word,op = first
    pattern = previous.shape(word)
    check(set(pattern)=={0,1},'Cannot express the acquired word with two slots')
    return (pattern,op),dict(counts=dict(counts),word=word,
               plans={str(k):v for k,v in tested.items()})


@cache
def layout(pattern,n,style):
    # Enumerate ordered splits. This assumes no semantic equivalence.
    # Every substitution is retested at the meter before it can be used.
    if n==1:
        return (0,)
    cuts = (n-1,) if style==0 else range(1,n)
    options = []
    for i in cuts:
        left = layout(pattern,i,style)
        right = tuple(i+j for j in layout(pattern,n-i,style))
        options.append(previous.substitute(pattern,left,right))
    return min(options,key=lambda x:(len(x),x))


def explore(names,probe,code,strategy='chosen',seed=None,matched=None):
    demand,mask,style,*pattern = code
    pattern = tuple(pattern)
    check(style in (0,1) and 0<mask<16 and set(pattern)=={0,1},'Invalid recipe')
    budget = len(names)**2
    rng = Random(seed)
    agenda,seen = [(j,) for j in names],[]
    first = None
    if matched is not None:
        agenda = [tuple(rng.sample(names,n)) for n in matched]
        check(len(agenda)<=budget,'Control exceeds calibration budget')
    while agenda and len(seen)<budget:
        tail = []
        for seq in agenda[:budget-len(seen)]:
            route = layout(pattern,len(seq),0 if strategy=='nested' else style)
            word = tuple(seq[j] for j in route)
            c,op = feature(probe(word))
            seen.append((seq,len(word),c,op))
            if op==demand and first is None:
                first = word
            if matched is None and mask>>c&1:
                tail.extend(seq+(b,) for b in names if b not in seq)
        if first is not None:
            break
        agenda = tail
    return first,dict(calls=len(seen),lengths=[len(x[0]) for x in seen],
                      forward=sum(x[1] for x in seen),trace=ident(seen))


def learn(pattern,op,names,probe):
    # Interventions on the continuation rule and the shape of the recursion.
    choices = []
    for mask,style in product(range(1,16),range(2)):
        program = [op,mask,style,*pattern]
        result,cost = explore(names,probe,program)
        price = (result is None,cost['forward'],cost['calls'],mask.bit_count(),mask,style)
        choices.append((price,program,result,cost))
    price,program,_,_ = min(choices)
    check(not price[0],'No valid continuation')
    return program,choices
