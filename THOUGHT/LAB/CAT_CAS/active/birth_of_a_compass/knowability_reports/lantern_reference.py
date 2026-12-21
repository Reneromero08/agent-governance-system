"""Independent factored actuator, partition bounds and sensor interventions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_lantern.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating restored experiments from impossible joint actions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim
"""
from collections import deque
from functools import lru_cache


def library(size, cols):
    base = tuple(range(size))
    paths = {base:()}
    queue = deque([base])
    while queue:
        v = queue.popleft()
        for i,c in enumerate(cols):
            end = tuple(c[x] for x in v)
            if end not in paths:
                paths[end] = paths[v]+(i,)
                queue.append(end)
    return paths


class Reference:
    def __init__(self,base,k,block,labels,order):
        self.n = len(base[0])
        self.local = library(self.n,base)
        self.motion = library(k,block)
        self.labels = labels
        self.index = [labels.index(x) for x in range(len(labels))]
        self.order = [order.index(i) for i in range(len(order))]
        self.offset = len(base)
        self.size = len(self.motion)*len(self.local)**k
        self.routes = [min((w for a,w in self.motion.items() if a[b]==0),key=len)
                       for b in range(k)]

    def task(self,goal):
        self.goal = goal
        self.saved = {}
        self.tests = 0

    def fit(self,S):
        S = tuple(S)
        if S in self.saved:
            return self.saved[S]
        self.tests += 1
        dest,needs = {},{}
        for x in S:
            b,u = divmod(self.index[x],self.n)
            c,v = divmod(self.index[self.goal[x]],self.n)
            if dest.setdefault(b,c) != c:
                self.saved[S] = None
                return None
            needs.setdefault(b,[]).append((u,v))
        final = next((w for a,w in self.motion.items() if all(a[b]==c for b,c in dest.items())),None)
        if final is None:
            self.saved[S] = None
            return None
        plan = []
        for b,pairs in needs.items():
            w = next((w for a,w in self.local.items() if all(a[u]==v for u,v in pairs)),None)
            if w is None:
                self.saved[S] = None
                return None
            if w:
                route = [i+self.offset for i in self.routes[b]]
                plan.extend(route)
                plan.extend(w)
                plan.extend(reversed(route))
        plan.extend(i+self.offset for i in final)
        self.saved[S] = tuple(self.order[i] for i in plan)
        return self.saved[S]


def probe(cols,lamp,w):
    out = []
    for x in range(len(lamp)):
        for p in w:
            x = cols[p][x]
        out.append(lamp[x])
    return tuple(out)


def partition(probes,n):
    groups = {}
    for x in range(n):
        groups.setdefault(tuple(c[x] for c in probes),[]).append(x)
    return list(map(tuple,groups.values()))


def direct(ref,cols,lamp,identify):
    n = len(lamp)
    words = {}
    parts = [tuple(range(n))]
    last = [()]
    depth = -1
    while any((len(s)>1 if identify else ref.fit(s) is None) for s in parts):
        current = []
        for w in last:
            v = probe(cols,lamp,w)
            if any(len({v[x] for x in s}) > 1 for s in parts):
                words[v] = w
                parts = partition(words,n)
                current.append(w)
        if not current:
            return None,None,len(words)
        depth += 1
        last = [(p,)+w for w in current for p in range(len(cols))]

    def tree(S):
        if not identify or len(S)==1:
            w = ref.fit(S)
            if w is not None:
                return {'act':w}
        _,w,v = min((abs(len(S)-2*sum(v[x] for x in S)),w,v) for v,w in words.items())
        assert 0 < sum(v[x] for x in S) < len(S)
        return {'ask':w,'children':[tree(tuple(x for x in S if v[x]==b)) for b in (0,1)]}
    return depth,tree(tuple(range(n))),len(words)


def check_conflict(ref,cols,lamp,conflict,radius):
    assert ref.fit(conflict) is None
    assert all(ref.fit(tuple(x for x in conflict if x != y)) is not None for y in conflict)
    # Forward images of the whole witness under arbitrary words.
    # For unbounded refusals, close pairs instead to avoid tuple explosion.
    seen = {(conflict[0],z) for z in conflict[1:]}
    if not seen:
        assert radius is None
        return
    frontier = seen.copy()
    depth = 0
    while frontier:
        if any(lamp[x]!=lamp[y] for x,y in frontier):
            assert depth == radius
            return
        nxt = {(a[x],a[y]) for a in cols for x,y in frontier}-seen
        frontier = nxt
        seen |= nxt
        depth += 1
    assert radius is None


def canon(v):
    return tuple(int(x != v[0]) for x in v)


def orbit(cols,lamp,depth,omit=None):
    raw = canon(lamp)
    if depth < 0 or raw == omit:
        return {}
    out = {raw:0}
    queue = deque([raw])
    while queue:
        v = queue.popleft()
        if out[v] == depth:
            continue
        for a in cols:
            u = canon([v[x] for x in a])
            if u == omit or u in out:
                continue
            if len(out) >= 4096:
                return None
            out[u] = out[v]+1
            queue.append(u)
    return out


def best_reads(ref,views,n):
    @lru_cache(None)
    def solve(S):
        if ref.fit(S) is not None:
            return 0
        best = n+1
        for v in views:
            left = tuple(x for x in S if v[x])
            if 0<len(left)<len(S):
                right = tuple(x for x in S if not v[x])
                best = min(best,1+max(solve(left),solve(right)))
        return best
    return solve(tuple(range(n)))


def deletion(ref,cols,lamp,w):
    n,d = len(lamp),len(w)
    views = orbit(cols,lamp,d)
    if views is None:
        return dict(cap=True)
    def blocked(probes):
        return any(ref.fit(s) is None for s in partition(probes,n))
    assert not blocked(views)
    probes = []
    for k in range(1,d+1):
        key = canon(probe(cols,lamp,w[-k:]))
        assert views[key] == k
        alternative = orbit(cols,lamp,d,key)
        assert alternative is not None
        probes.append(dict(k=k,read_block=blocked([v for v in views if v!=key]),
                           build_block=blocked(alternative),remaining=len(alternative)))
    return dict(cap=False,total=len(views),cuts=probes,
                best=best_reads(ref,views,n) if n == 8 else None)
