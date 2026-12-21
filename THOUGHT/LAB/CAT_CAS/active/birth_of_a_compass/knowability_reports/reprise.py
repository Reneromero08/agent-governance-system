"""Turn a partition into an experiment by pulling it back through an action.

FRAME: readout
OFF-FRAME: identifying an original state from destructive experiments
CARRIER: catalytic_tape
REPRO: python3 -B audit_reprise.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning observational partitions into new experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from collections import deque
from functools import lru_cache
from itertools import combinations, product
from afterword import audit


class Cap(Exception):
    pass


def calibrate(call, bound, actions, prior, rule):
    # A matching literal as long as the whole tape fixes the entire trace.
    home = audit(rule, '1', '01', lambda q: call('',q))
    log = {'':str(int(home))}
    def bit(w):
        if w not in log:
            bit(w[:-1])
            prev = log[w[:-1]]
            log[w] = prev+str(int(call(w,prev+'1')))
        return log[w][-1]

    tests = ['']
    changes = []
    while True:
        reps = []
        rows = {}
        edges = []
        aliases = []
        def locate(p):
            row = ''.join(bit(p+t) for t in tests)
            if row not in rows:
                rows[row] = len(reps)
                reps.append(p)
            elif p!=reps[rows[row]]:
                aliases.append((p,reps[rows[row]]))
            return rows[row]
        locate('')
        for p in reps:
            edges.append([locate(p+a) for a in actions])
        assert len(reps)<=bound
        if len(reps)==bound:
            return dict(reps=reps, edges=edges, lamp=''.join(bit(p) for p in reps),
                        tests=tests, changes=changes)
        def proposals():
            for t in prior:
                if set(t)<=set(actions) and len(t)<bound:
                    yield t, None
            for k in range(1,bound):
                for path in product(actions, repeat=k):
                    for t in tests:
                        if len(t)+k<bound:
                            yield ''.join(path)+t,t
        seen = set(tests)
        for t,parent in proposals():
            if t in seen:
                continue
            seen.add(t)
            diff = next(((p,q) for p,q in aliases if bit(p+t)!=bit(q+t)),None)
            if diff:
                changes.append([len(reps),t,parent,*diff])
                tests.append(t)
                break
        else:
            return None


def traces(model,w):
    result = []
    for i in range(len(model['lamp'])):
        v = model['lamp'][i]
        for a in w:
            i = model['edges'][i][int(a)]
            v += model['lamp'][i]
        result.append(v)
    return tuple(result)


def splitmask(values):
    return sum(1<<k for k,(x,y) in enumerate(combinations(values,2)) if x!=y)


def extend(model):
    # Coordinate k says whether two original states have distinct traces.
    pairs = list(combinations(range(len(model['lamp'])),2))
    start = splitmask(model['lamp'])
    pos = {p:1<<i for i,p in enumerate(pairs)}
    pull = {}
    for a in range(len(model['edges'][0])):
        c = [row[a] for row in model['edges']]
        pull[str(a)] = [(1<<k,pos.get(tuple(sorted((c[i],c[j]))),0))
                        for k,(i,j) in enumerate(pairs) if not (start>>k)&1]
    def step(mask,a):
        return start | sum(i for i,j in pull[a] if j & mask)
    return start,tuple(pull),step


def maximal(bank):
    frontier = {}
    for p in sorted(bank,key=lambda m:-m.bit_count()):
        if not any((p & q)==p for q in frontier):
            frontier[p] = bank[p]
    return frontier


def generate(model):
    start,abc,step = extend(model)
    keep = {start:''}
    seen = {start}
    queue = deque([start])
    made = 0
    while queue:
        p = queue.popleft()
        if p not in keep:
            continue
        w = keep[p]
        for a in abc:
            q = step(p,a)
            made += 1
            if q in seen:
                continue
            seen.add(q)
            if len(seen)>30000:
                raise Cap('partitions')
            if any((q & r)==q for r in keep):
                continue
            keep = {r:v for r,v in keep.items() if (r & q)!=r}
            keep[q] = a+w
            queue.append(q)
    return keep,dict(derived=made, distinct=len(seen), frontier=len(keep))


def blocks(values):
    parts = {}
    for i,x in enumerate(values):
        parts[x] = parts.get(x,0) | 1<<i
    return tuple(parts.values())


def adaptive(model, menu):
    tests = [(w,blocks(traces(model,w))) for w in sorted(menu.values(),key=lambda w:(len(w),w))]
    policy = {}
    @lru_cache(None)
    def cost(S):
        if S.bit_count()<=1:
            return 0
        best = 100
        for w,groups in tests:
            cut = tuple(S & g for g in groups if S & g)
            if len(cut)<2:
                continue
            price = 1+max(cost(T) for T in cut)
            if price<best:
                best = price
                policy[S] = w
                if best==1:
                    break
        return best
    return cost((1<<len(model['lamp']))-1),policy


def static(model, menu):
    tests = sorted(menu,key=lambda m:(-m.bit_count(),len(menu[m]),menu[m]))
    n = len(model['lamp'])
    goal = (1<<(n*(n-1)//2))-1
    @lru_cache(None)
    def cover(missing):
        if not missing:
            return ()
        # A solution must include a script that separates this pair.
        pivot = missing & -missing
        best = None
        for m in tests:
            if not pivot & m:
                continue
            rest = cover(missing & ~m)
            candidate = (menu[m],)+rest
            if best is None or len(candidate)<len(best):
                best = candidate
            if len(best)==1:
                break
        assert best is not None
        return best
    return cover(goal)


def pair_bank(model):
    choices = {}
    for i,j in combinations(range(len(model['lamp'])),2):
        queue = deque([(i,j,'')])
        visited = set()
        while queue:
            x,y,w = queue.popleft()
            if (x,y) in visited:
                continue
            visited.add((x,y))
            if model['lamp'][x]!=model['lamp'][y]:
                choices.setdefault(splitmask(traces(model,w)),w)
                break
            for a,(u,v) in enumerate(zip(model['edges'][x],model['edges'][y])):
                if u!=v:
                    queue.append((u,v,w+str(a)))
        else:
            raise AssertionError('state pair equivalent')
    return choices


def identify(model, strategy, experiment, fixed=False):
    # The source returns a reader for a sealed trace, with no more actions.
    n = len(model['lamp'])
    S = (1<<n)-1
    path = []
    while S.bit_count()>1:
        if len(path)>=10:
            raise Cap('copies')
        w = strategy[len(path)] if fixed else strategy[S]
        call = experiment(w)
        expected = traces(model,w)
        remaining = {expected[i] for i in range(n) if S>>i&1}
        queries = []
        while len(remaining)>1:
            vocabulary = {v[i:j] for v in remaining for j in range(1,len(v)+1) for i in range(j)}
            def score(q):
                return abs(2*sum(q in v for v in remaining)-len(remaining)),len(q),q
            q = min(vocabulary,key=score)
            y = call(q)
            queries.append([q,int(y)])
            remaining = {v for v in remaining if (q in v)==y}
        actual, = remaining
        path.append([S,w,queries])
        S &= sum(1<<i for i,v in enumerate(expected) if v==actual)
    return model['reps'][S.bit_length()-1],path
