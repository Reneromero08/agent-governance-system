"""Make simultaneous instruments by resolving disjoint reply collisions.

FRAME: readout
OFF-FRAME: one-bit measurement design for unknown equality partitions
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_stencil.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, reuse discoveries to measure before the task is known
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software measurement on archived fragments
"""
from functools import lru_cache
from itertools import combinations
from time import monotonic
import sys

from audit_graft import ROOT,open_record,pack,envelope,transition,seal,digest

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/063.plan.json'
PIN = 'e4a9ebfaa066003cfe9bbe62f5cca7e54536c5123cc62a3f266db72c9c8a23c7'
KIND = 'compass.stencil.rules.v1'


def compile_rows(n):
    pool = {1<<i:() for i in range(n)}
    for size in (2,3):
        for x in list(pool):
            if x.bit_count()==size-1:
                for j in range(n):
                    y = 1<<j
                    if not x&y:
                        pool.setdefault(x|y,(x,y))
    return pool


def collision_basis(k,d):
    old = (1<<k)-1
    classes = [i for i in range(1<<(k+d)) if (i&old).bit_count()<=1]
    return [(a,b) for a,b in combinations(classes,2) if not a&b]


def cost(rule):
    return len(rule),sum(a.bit_count() for a in rule),tuple(sorted(rule))


def induce(k,d,arity,prior):
    n = k+d
    recipes = compile_rows(n)
    rows = sorted(x for x in recipes if x.bit_count()<=arity)
    pairs = collision_basis(k,d)
    cover = {q:sum(1<<i for i,(a,b) in enumerate(pairs) if bool(q&a)!=bool(q&b))
             for q in rows}
    todo = (1<<len(pairs))-1
    # Keep the search independent of the analytical code families.
    options = [[q for q in rows if cover[q]>>i&1] for i in range(len(pairs))]
    order = sorted(range(len(pairs)),key=lambda i:len(options[i]))
    states = {}
    best = tuple(prior)
    def branch(missing,program):
        nonlocal best
        if not missing:
            if cost(program)<cost(best):
                best = program
            return
        if len(program)>=len(best):
            return
        key = cost(program)[:2]
        if missing in states and states[missing]<=key:
            return
        states[missing] = key
        assert len(states)<5000000
        pivot = next(i for i in order if missing>>i&1)
        choices = sorted(options[pivot],key=lambda r:(-(cover[r]&missing).bit_count(),r))
        for q in choices:
            branch(missing&~cover[q],program+(q,))
    branch(todo,())
    examples = []
    missing = todo
    for q in best:
        hit = missing&cover[q]
        assert hit
        examples.append(pairs[(hit&-hit).bit_length()-1])
        missing &= ~cover[q]
    assert not missing
    return dict(k=k,d=d,arity=arity,program=best,states=len(states),
                obligations=len(pairs),failures=examples,joins=[recipes[q] for q in best])


def partitions(n):
    def grow(label):
        if len(label)==n:
            yield label
        else:
            for v in range(max(label,default=-1)+2):
                yield from grow(label+[v])
    yield from grow([])


def brute(rule):
    k,d = rule['k'],rule['d']
    n = k+d
    ops = [i for i in range(1,1<<n) if i.bit_count()<=rule['arity']]
    tests = set()
    count = 0
    for labels in partitions(n):
        if len(set(labels[:k]))<k:
            continue
        count += 1
        choices = [0]+[sum(1<<j for j,u in enumerate(labels) if u==v)
                        for v in set(labels)]
        tests.update(combinations(sorted(choices),2))
        assert len({tuple(bool(mask&p) for mask in rule['program']) for p in choices})==len(choices)
    assert len(tests)==rule['obligations']
    tests = sorted(tests)
    # Exhaustively exclude all cheaper reply counts. Only the largest
    # cheaper size is needed since extra questions preserve separation.
    cov = {q:sum(1<<j for j,(x,y) in enumerate(tests) if (not x&q)!=(not y&q))
           for q in ops}
    full = (1<<len(tests))-1
    trials = 0
    for combo in combinations(ops,len(rule['program'])-1):
        code = 0
        for q in combo:
            code |= cov[q]
        assert code!=full
        trials += 1
    return count,trials


def graph(k,d):
    return k+d-min(k//2,(k+d)//3)


@lru_cache(None)
def analytic(k,d):
    # Packing several cycles reduces to one with their combined size.
    candidates = [(graph(k,d),0,0)]
    for m in range(3,(k+d)//2+1):
        for u in range(max(0,2*m-k),min(d,m//2)+1):
            candidates.append((m+graph(k-2*m+u,d-u),m,u))
    return min(candidates)


def train():
    assert digest(PLAN.read_bytes())==PIN
    library = []
    for n in range(1,7):
        for k in range(n+1):
            prior = tuple(1<<j for j in range(n))
            for arity in (1,2,3):
                item = induce(k,n-k,arity,prior)
                item['partitions'],item['cheaper'] = brute(item)
                prior = item['program']
                if arity==2:
                    assert len(prior)==graph(k,n-k)
                library.append(item)
    assert sum(r['states'] for r in library)<5000000
    return library


def main(mode):
    assert __debug__ and mode in ('record','check')
    start = monotonic()
    library = train()
    improvements = []
    for x in library:
        if x['arity']==3:
            k,d = x['k'],x['d']
            m = len(x['program'])
            if m<analytic(k,d)[0]:
                improvements.append([k,d,m,analytic(k,d)[0]])
    payload = dict(plan=PIN,library=library,improvements=improvements)
    raw = envelope(KIND,payload,[transition({},payload,'project',0)],'seal combinators')
    seal('stencil_rules.holo',raw,mode=='record')
    print('templates',len(library),'states',sum(x['states'] for x in library),
          'cheaper',sum(x['cheaper'] for x in library),'wins',improvements,'wall',monotonic()-start)


if __name__=='__main__':
    main(sys.argv[1])
