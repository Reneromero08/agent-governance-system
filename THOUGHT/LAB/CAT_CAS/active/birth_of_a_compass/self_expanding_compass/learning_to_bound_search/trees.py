"""Execute a learned fold on a graph of possible experiments.

FRAME: bridge
CONSTRUCTION INPUTS: public response columns, remaining row sets, inherited instructions and simulated development paths
VERIFICATION INPUTS: target labels, paid readouts and independent optimum withheld from program construction
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite
"""
from functools import lru_cache
from itertools import product
from math import prod

from journal import check

# Instruction operands are small integers so that the interpreter can run
# from either a reference program or a differential neural readout.
REDUCE = (max,min,sum,prod,len)
JOIN = (lambda a,b:a*b, lambda a,b:abs(a-b),lambda a,b:max(a,b),lambda a,b:a+b)
LANGUAGE = tuple(product(range(4),range(len(REDUCE)),range(6),range(len(JOIN))))
NATIVE = tuple(product((-1,0,1),(-1,0,1),(-1,0,1),(-1,0,1,2)))


def predict(code,sizes,child):
    reject,aggregate,local,op = code
    failed = [v is None for v in child]
    if (False,all(failed),failed[0],any(failed))[reject]:
        return None
    term = (0,1,len(sizes),sum(sizes),max(sizes),sum(x*x for x in sizes))[local]
    return JOIN[op](term,REDUCE[aggregate]([x or 0 for x in child]))


def partitions(n,slots,ceiling=None):
    # Unordered, positive counts. Permit as few as two children.
    if ceiling is None:
        ceiling = n-1
    if n<=ceiling:
        yield (n,)
    if slots>1:
        for i in range(min(n-1,ceiling),(n+slots-1)//slots-1,-1):
            for rest in partitions(n-i,slots-1,i):
                yield (i,)+rest


def floor_book(law,n,arity,observed=None):
    # Each invented split is a counterexample to the current charge.
    # Process by size, so children already satisfy all their inequalities.
    b = [0,0]
    inserted,examined = [],0
    for m in range(2,n+1):
        guess = (observed or {}).get(m,m*(m-1))
        for shape in partitions(m,arity):
            examined += 1
            cost = predict(law,shape,[b[s] for s in shape])
            if cost<guess:
                inserted.append([m,guess,list(shape),cost])
                guess = cost
        b.append(guess)
    return b,inserted,examined


def huffman(n,r):
    # Analytic control for arbitrary r-ary prefix trees.
    power,depth = 1,0
    while power*r<=n:
        power *= r
        depth += 1
    return (depth+1)*n-(power*r-n)//(r-1)


@lru_cache(None)
def bound(study,law,n,r):
    if study==0:
        return tuple([0]*(n+1)),0
    if study==1:
        return tuple([0,0]+list(range(2,n+1))),0
    if study==2:
        book,_,tests = floor_book(law,n,r)
        return tuple(book),tests
    if study==3:
        return tuple([0]+[huffman(i,r) for i in range(1,n+1)]),n
    raise ValueError('Unrecognized bound')


def split_masks(table):
    masks = []
    for col in table:
        bins = {}
        for i,c in enumerate(col):
            bins[c] = bins.get(c,0)|(1<<i)
        masks.append(tuple(bins.values()))
    return masks


def leverage(prior,sizes):
    # In a single context every distinct row has a different required
    # answer. Then A=B, C=0 and all query prices equal one.
    a,b,c,p = prior
    n = sum(sizes)
    return (a+b)*(n*n-sum(s*s for s in sizes))//2


class EmptyBudget(Exception):
    pass


def compile_tree(table,depth,prior,law=None,tactic=(0,0,0,0),limit=None,detail=False):
    # The work budget counts one column inspection per expanded state
    # and one per attempted edge. Setup and time are also reported.
    n = len(table[0])
    check(n>1 and all(len(row)==n for row in table),'Invalid experiment matrix')
    columns = split_masks(table)
    cap = max(2,max(map(len,columns)))
    kind,order,child_order,partial = tactic
    greedy = law is None
    floors,prep = bound(kind,tuple(law or ()),n,cap)
    meter = dict(states=0,columns=0,attempts=0,descents=0,pruned=0,partial=0,hits=0,
                 preparations=prep,mask_tests=0)
    memo = {}
    audit = []

    def charge(k,v):
        if limit is not None and meter['columns']+meter['attempts']+v>limit:
            raise EmptyBudget()
        meter[k] += v

    def solve(mask,d):
        n = mask.bit_count()
        if n==1:
            return 0
        if d==0 or (kind and n>cap**d):
            return None
        key = (mask,d)
        if key in memo:
            meter['hits'] += 1
            return memo[key][0]
        meter['states'] += 1
        charge('columns',len(columns))
        items = []
        used = set()
        for idx,parts in enumerate(columns):
            meter['mask_tests'] += len(parts)
            cut = tuple(sorted(x&mask for x in parts if x&mask))
            if len(cut)<2 or cut in used:
                continue
            used.add(cut)
            size = tuple(z.bit_count() for z in cut)
            gain = leverage(prior,size)
            estimate = n+sum(floors[s] for s in size) if kind else 0
            score = ((-gain,), (estimate,-gain),(-len(cut),-gain),
                     (estimate,max(size),-size.count(1)),(max(size),-gain),
                     (estimate,-size.count(1),-len(cut)))[order]
            items.append((score,idx,estimate,cut))
        items.sort()
        best = None
        choice = None
        log = []
        for _,idx,estimate,cut in (items[:1] if greedy else items):
            charge('attempts',1)
            if kind and best is not None and estimate>=best:
                meter['pruned'] += 1
                if detail:
                    log.append([idx,'bound',estimate])
                continue
            parts = sorted(cut,key=int.bit_count,reverse=bool(child_order))
            values = []
            bill = estimate
            for z in parts:
                meter['descents'] += 1
                v = solve(z,d-1)
                if v is None:
                    break
                values.append(v)
                if partial and kind and best is not None and len(values)<len(parts):
                    bill += v-floors[z.bit_count()]
                    if bill>=best:
                        meter['partial'] += 1
                        break
            cost = None
            if len(values)==len(parts):
                cost = n+sum(values) if greedy else predict(law,[x.bit_count() for x in parts],values)
                if best is None or cost<best:
                    best,choice = cost,idx
            if detail:
                log.append([idx,'expanded',values,cost])
        memo[key] = best,choice
        if detail:
            audit.append([mask,d,best,choice,log])
        return best

    def emit(mask,d):
        if mask.bit_count()==1:
            return mask.bit_length()-1
        idx = memo[mask,d][1]
        replies = {table[idx][i] for i in range(len(table[idx])) if mask>>i&1}
        return [idx,[[x,emit(sum(1<<i for i,t in enumerate(table[idx]) if t==x and mask>>i&1),d-1)]
                     for x in sorted(replies)]]

    root = (1<<n)-1
    try:
        value = solve(root,depth)
        state = ('unresolved' if greedy else 'infeasible') if value is None else 'ready'
    except EmptyBudget:
        state,value = 'exhausted',None
    meter['work'] = meter['columns']+meter['attempts']
    meter['stored'] = len(memo)
    return dict(status=state,bill=value,tree=None if value is None else emit(root,depth),
                meter=meter,trace=audit)


def follow(tree,column):
    route = []
    while type(tree) is list:
        i,options = tree
        reply = column(i)
        route.append([i,reply])
        tree = dict(options)[reply]
    return tree,route
