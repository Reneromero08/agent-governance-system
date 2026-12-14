"""A block probe interpreter. The question masks and sensor relations come from weights.

FRAME: bridge
CONSTRUCTION INPUTS: inherited table programs, probe address and one paid bit at a time
VERIFICATION INPUTS: separate exhaustive conditional-family and raw-column checks
CARRIER: catalytic_tape
REPRO: python -B run_sensors.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change how to probe when the sensor model fails
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed noiseless anonymous devices with one binary answer per query
"""
from functools import lru_cache
from itertools import product
from evidence import check


def cost(n):
    return 2*(n-1).bit_length()+1


def mask(items):
    return sum(1<<i for i in items)


def indices(x):
    while x:
        b = x&-x
        yield b.bit_length()-1
        x ^= b


def predicted(law,occupied,query):
    slot = int(bool(occupied&query))+int(not occupied&~query)
    return (law>>slot)&1


def joint(laws,plan):
    # Distinguish the two children that can contain witnesses.
    # A single occupied child needs no commitment to a sensor.
    for i,p in product(range(len(laws)),(1,2,3)):
        law = laws[i]
        x = predicted(law,p,plan[0])
        y = predicted(law,p,plan[x+1])
        yield (x,y),(p,i if p==3 else -1)


@lru_cache(maxsize=32)
def transitions(code):
    check(len(code)==10,'Invalid sensor program')
    table = {}
    for key,label in joint(code[:2],code[2:5]):
        check(table.setdefault(key,label)==label,'Indistinguishable branch')
    return table


def cut(n,policy):
    return (1,n-1,max(1,n//3),n//2,(n+1)//2)[policy]


def blocks(lo,hi,policy,full):
    mid = lo+cut(hi-lo,policy)
    children = [(lo,mid),(mid,hi)]
    a,b = [(1<<u)-(1<<l) for l,u in children]
    other = full^(a|b)
    def build(op):
        return (a if op&1 else 0)|(b if op&2 else 0)|(other if op&4 else 0)
    return children,build


def act(n,code,ask):
    # Only ask(mask) sees observations. No truth data or condition
    # identifier, including at the final challenge.
    table = transitions(tuple(code))
    full = (1<<n)-1
    lo,hi = 0,n
    while hi-lo>1:
        children,build = blocks(lo,hi,code[-1],full)
        x = ask(build(code[2]))
        y = ask(build(code[3+x]))
        occupied,i = table[x,y]
        if occupied!=3:
            lo,hi = children[occupied-1]
            continue
        pick,end = code[5+i],code[7+i]
        found = 0
        for l,r in children:
            while r-l>1:
                pair,make = blocks(l,r,code[-1],full)
                bit = ask(make(pick&7))
                l,r = pair[(pick>>3)^bit]
            found |= 1<<l
        if found==full:
            return found
        signal = ask(found if end&1 else full^found)
        return found if signal==end>>3 else None
    return 1<<lo


def traced(n,emit,limit):
    log = {}
    def query(q):
        check(0<q<((1<<n)-1),'Improper question')
        if q not in log:
            check(len(log)<limit,'Exceeded cap')
            log[q] = emit(q)
            check(log[q] in (0,1),'Unexpected answer')
        return log[q]
    return query,log
