"""Select a way to extend the partial question from synthetic unresolved histories.

FRAME: bridge
CONSTRUCTION INPUTS: parent programs, virtual histories and a language of bounded traversals
VERIFICATION INPUTS: exhaustive small games and post-freeze switch banks
CARRIER: catalytic_tape
REPRO: python -B run_generation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to construct questions from a capacity invariant
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied partial assignment language, binary queries, two inversions
"""
from random import Random
from itertools import product
from evidence import check,ident
from build_query import Bank,Search,response,live,update
from capacity_grammar import prices


def synthesize(reader,n,seed,each):
    rng = Random(seed)
    full = (1<<n)-1
    groups = {(d,i):[] for d in (2,4) for i in (0,1,2)}
    for i in range(15000):
        if all(len(x)==each for x in groups.values()):
            break
        count = rng.choice((2,4))
        probe = rng.sample(range(1,full),rng.randrange(n+3,2*n+3))
        d = rng.randrange(count)
        s = sum(1<<j for j in rng.sample(range(n),rng.choice((1,2,2,3,4,n))))
        flips = rng.sample(probe,rng.randrange(3))
        log = [(q,response(reader,s,d,q)^int(q in flips)) for q in probe]
        rows = []
        for t,u in product(range(1,full+1),range(count)):
            credit = 2
            for q,z in log:
                credit -= int(response(reader,t,u,q)!=z)
                if credit<0:
                    break
            else:
                rows.append((t,u,credit))
        m = Bank(reader,n,rows)
        if m.answer(m.start):
            continue
        k = rng.choice((2,3,4))
        case = 2 if not m.small else int(m.price(m.start,k)>1<<k)
        group = groups[count,case]
        if len(group)<each:
            group.append((log,k,rows))
    check(all(len(x)==each for x in groups.values()),'Missing stratum')
    return [(d,i,*entry) for (d,i),records in groups.items() for entry in records]


def walk(search,state,used,k,offer=None):
    m = search.m
    mass = sum(x.bit_count()*v for x,v in zip(state,prices(m.rec,k)[1:],strict=True))
    label = m.answer(state)
    if not mass or label or not k:
        target = bool(live(state)&m.small)
        solved = mass if label else 0
        return int(not target or bool(label)),solved if target else 0,solved,0,label
    menu = None if offer is None else offer(m,used,k)
    q = search.ask(state,used,k,control=menu)
    col = m.column(q)
    a,b = [walk(search,update(state,y),used|{q},k-1,offer) for y in (~col,col)]
    return min(a[0],b[0]),a[1]+b[1],a[2]+b[2],a[3]+b[3]-mass,[q,a[4],b[4]]


def fit(reader,gate):
    data = synthesize(reader,6,892871,16)
    roots = [(Bank(reader,6,rows),set(dict(log)),k) for d,t,log,k,rows in data]
    rng = Random(312552)
    language = list(product((1,2,3,4),range(6),range(5),range(5),range(3)))
    studied = {}
    def score(spec):
        if spec not in studied:
            code = list(gate)+list(spec)
            totals = [0]*5
            for m,used,k in roots:
                search = Search(m,code)
                result = walk(search,m.start,used,k)
                for i,v in enumerate(result[:4]):
                    totals[i] += v
                totals[-1] -= sum(search.work[:2])
            studied[spec] = tuple(totals)
        return studied[spec]
    best = max(rng.sample(language,32),key=score)
    for _ in range(3):
        nearby = [t for t in language if sum(x!=y for x,y in zip(best,t,strict=True))<=1]
        pick = max(nearby,key=score)
        if pick==best:
            break
        best = pick
    print('traversals',len(studied),'chosen',best,score(best),flush=True)
    return list(gate)+list(best),dict(roots=data,scores=sorted(studied.items()),
                                     value=score(best),model=ident(reader))
