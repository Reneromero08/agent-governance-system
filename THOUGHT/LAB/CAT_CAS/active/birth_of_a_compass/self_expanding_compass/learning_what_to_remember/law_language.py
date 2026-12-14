"""Search for the smallest family of new exchangeable prediction machines.

FRAME: bridge
CONSTRUCTION INPUTS: unlabeled paid bit tables, old predictions, two-error tolerance and a state ceiling
VERIFICATION INPUTS: separate device implementation, fresh supports, cold replay and proof obligations
CARRIER: catalytic_tape
REPRO: python -B run_law_growth.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, expand a sensor language from unexplained readings
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite commutative machines, known binary query and error interfaces
"""
from itertools import product,combinations
from functools import cache
from evidence import check,ident
from sensor_program import predicted


def canonical(t):
    # Number by breadth first discovery. Ignore names outside the hidden support.
    found = 0
    for i,w in enumerate(t):
        if i//2>found or w>found+1:
            return False
        found = max(found,w)
    return found==len(t)//2-1


def commute(t):
    return all(t[2*t[2*s]+1]==t[2*t[2*s+1]] for s in range(len(t)//2))


def machines(k):
    for t in product(range(k),repeat=2*k):
        if canonical(t) and commute(t):
            for accept in range(1,2**k-1):
                yield t,accept
    if k==1:
        yield (0,0),0
        yield (0,0),1


@cache
def value(machine,misses,hits):
    table,outputs = machine
    state = 0
    for i in range(misses):
        state = table[2*state]
    for i in range(hits):
        state = table[2*state+1]
    return (outputs>>state)&1


def emit(machine,s,q):
    return value(machine,(s&~q).bit_count(),(s&q).bit_count())


def encode(machine):
    t,y = machine
    k = len(t)//2
    word = sum(v*k**i for i,v in enumerate(t))
    return [k,y,word%256,word//256]


def decode(code):
    check(len(code)%4==0 and len(code)>0,'Bad machine list')
    bank = []
    for i in range(0,len(code),4):
        k,v,a,b = code[i:i+4]
        check(1<=k<=3 and v<1<<k,'Bad output word')
        t = tuple(((a+256*b)//(k**j))%k for j in range(2*k))
        check(canonical(t) and commute(t) and encode((t,v))==list(code[i:i+4]),
              'Not a canonical exchangeable program')
        bank.append((t,v))
    return bank


def covers(pool,need):
    # Every word has one hidden device and one fixed support. Covers
    # can share a machine across words, without linking their supports.
    active = sorted(pool,key=encode)
    if not need:
        return [()]
    union = 0
    for m in active:
        union |= pool[m]
    if union&need!=need:
        return []
    for count in range(1,len(active)+1):
        choices = []
        for row in combinations(active,count):
            combined = 0
            for machine in row:
                combined |= pool[machine]
            if combined&need==need:
                choices.append(row)
        if choices:
            return choices
    raise ValueError('Inconsistent cover')


def learn(reader,n,observations):
    check(len(reader)==26,'Unknown parent')
    masks = range(1,(1<<n)-1)
    words = []
    for log in observations:
        check(sorted(q for q,_ in log)==list(masks),'Incomplete public experiment')
        words.append(sum(z<<(q-1) for q,z in log))
    def columns(fn):
        return tuple(sum(fn(s,q)<<(q-1) for q in masks) for s in range(1,1<<n))
    def fits(table):
        return sum(1<<i for i,w in enumerate(words) if any(
            (w^prediction).bit_count()<=2 for prediction in table))
    full = (1<<len(words))-1
    prior = broad = 0
    for code in range(8):
        matched = fits(columns(lambda s,q:predicted(code,s,q)))
        broad |= matched
        if code in reader[20][:2]:
            prior |= matched
    need = full^prior
    check(need and broad!=full,'No evidenced representational failure')
    pool,version,stages = {},{},[]
    for depth in range(1,4):
        tested = 0
        for model in machines(depth):
            tested += 1
            table = columns(lambda s,q:emit(model,s,q))
            if table in version:
                version[table].append(model)
                continue
            version[table] = [model]
            matched = fits(table)&need
            if matched:
                pool[model] = matched
        covered = 0
        for b in pool.values():
            covered |= b
        choices = covers(pool,need)
        stages.append((depth,tested,len(version),len(pool),full&~(prior|covered),len(choices)))
        if choices:
            break
    check(choices,'No adequate language at the state ceiling')
    selected = sorted({m for row in choices for m in row},key=encode)
    classes = {v[0]:v for v in version.values() if v[0] in selected}
    # Distinct transition descriptions of a selected table must be
    # observationally equivalent on arbitrarily long nonempty words.
    for m,variants in classes.items():
        check(all(equivalent(m,w) for w in variants),'Indistinguishable here, unresolved later')
    code = [x for m in selected for x in encode(m)]
    check(len(code)<=13 and decode(code)==selected,'Cannot store version space')
    tables = [columns(lambda s,q:predicted(v,s,q)) for v in reader[20][:2]]
    tables += [columns(lambda s,q:emit(m,s,q)) for m in selected]
    family = [[(j,s) for j,table in enumerate(tables)
               for s,b in enumerate(table,1) if (b^w).bit_count()<=2] for w in words]
    check(all(family),'Unexplained training event')
    print('unexplained',need.bit_count(),(full^broad).bit_count(),
          'stages',stages,'choices',choices,'program',code,flush=True)
    return code,dict(model=ident(reader),words=words,prior=prior,broad=broad,need=need,
                     stages=stages,cover=choices,aliases=list(classes.values()),
                     pool=list(pool.items()),family=family,program=code)


def equivalent(left,right):
    (a,x),(b,y) = left,right
    stack,seen = [(0,0)],set()
    while stack:
        i,j = stack.pop()
        for w in range(2):
            p,q = a[2*i+w],b[2*j+w]
            if (x>>p)&1!=(y>>q)&1:
                return False
            if (p,q) not in seen:
                seen.add((p,q))
                stack.append((p,q))
    return True
