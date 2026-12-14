"""Fit conditional samplers on anonymous unresolved families and all reply paths.

FRAME: bridge
CONSTRUCTION INPUTS: learned inverse and sensor machines, virtual experiments, finite operator set
VERIFICATION INPUTS: literal enumeration, disjoint held-out fixtures and matched budgets
CARRIER: catalytic_tape
REPRO: python -B run_preimage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invert learned sensor machines to construct separating questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fold machines, supplied ranking operators and two inversions
"""
from itertools import product
from random import Random
from evidence import check,ident
from build_query import Bank,live,update,response
from capacity_grammar import prices
from inverse_language import opening
from packed_inverse import generate
from preimage_search import Driver,context


def virtual(reader,seed,each):
    rng = Random(seed)
    pools = {i:[] for i in range(3)}
    for _ in range(20000):
        n = rng.choice((6,7,8))
        k = rng.choice((3,4))
        d = rng.randrange(4)
        size = rng.choice((1,2,2,3,4,n-1,n))
        s = sum(1<<j for j in rng.sample(range(n),size))
        qs = opening(n,reader[28])
        target = len(qs)+rng.randrange(n+1)
        while len(qs)<target:
            q = rng.randrange(1,(1<<n)-1)
            if q not in qs:
                qs.append(q)
        flips = rng.sample(qs,rng.randrange(3))
        log = [(q,response(reader,s,d,q)^int(q in flips)) for q in qs]
        rows,_ = generate(reader,n,log)
        m = Bank(reader,n,rows)
        if m.answer(m.start):
            continue
        pool = pools[context(m,k)]
        if len(pool)<each:
            pool.append((n,k,log,rows))
        if all(len(p)==each for p in pools.values()):
            return list(pools.values())
    raise ValueError('No coverage')


def evaluate(driver,state,used,k):
    m = driver.m
    label = m.answer(state)
    total = sum(w*x.bit_count() for w,x in zip(prices(m.rec,k)[1:],state,strict=True))
    if label or not total or not k:
        target = bool(live(state)&m.small)
        return int(bool(label) or not target),total if label else 0,0,label
    q = driver.query(state,used,k)
    c = m.column(q)
    a,b = [evaluate(driver,update(state,z),used|{q},k-1) for z in (~c,c)]
    return min(a[0],b[0]),a[1]+b[1],a[2]+b[2]-total,[q,a[3],b[3]]


def measure(reader,roots,spec):
    total = [0]*5
    for m,k,used in roots:
        d = Driver(reader,m,list(spec)*3,k)
        result = evaluate(d,m.start,used,k)
        mass = sum(w*x.bit_count() for w,x in zip(prices(m.rec,k)[1:],m.start,strict=True))
        total[0] += result[0]
        total[1] += 1000000*result[1]//mass
        total[2] += 1000000*result[2]//mass
        total[3] -= sum(d.policy.work[:2])
        total[4] -= d.counts[1]
    return tuple(total)


def optimize(reader,roots,rng):
    values = {}
    def score(spec):
        if spec not in values:
            values[spec] = measure(reader,roots,spec)
        return values[spec]
    # Start with the inherited beam, uniform sampling and every nonempty
    # Boolean predicate. Change one coordinate at a time from the winner.
    pool = [(0,0,0,0)]+[(op,0,0,0) for op in range(1,16)]
    grid = list(product(range(1,16),range(6),range(4),range(3)))
    best = max(pool+rng.sample(grid,12),key=score)
    if not best[0]:
        start = max((item for item in values if item[0]),key=score)
    else:
        start = best
    for _ in range(3):
        local = [t for t in grid if sum(x!=y for x,y in zip(start,t,strict=True))==1]
        picked = max([start,*local],key=score)
        best = max(best,picked,key=score)
        if picked==start:
            break
        start = picked
    uniform = (15,*best[1:])
    print('route',len(roots),'tried',len(values),best,score(best),
          'parent',score(pool[0]),'uniform',score(uniform),flush=True)
    return list(best),dict(results=sorted(values.items()),value=score(best),
                           uniform=score(uniform),parent=score(pool[0]))


def learn(reader):
    pools = virtual(reader,419853,28)
    rng = Random(49828475)
    program,records = [],[]
    for pool in pools:
        roots = [(Bank(reader,n,rows),k,set(dict(log))) for n,k,log,rows in pool]
        spec,report = optimize(reader,roots,rng)
        program.extend(spec)
        records.append(report)
    return program,dict(model=ident(reader),training=pools,choices=records)
