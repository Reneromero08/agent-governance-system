"""Infer action patterns on anonymous points and compile them on a measured board.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_motifs.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning portable action patterns from incompatible movements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim
"""
from collections import Counter, deque
from itertools import combinations, permutations
from math import lcm

from switchyard import WORD, join


def pad(p):
    return p + bytes(range(len(p), 256))


def inverse(p):
    out = bytearray(len(p))
    for a,b in enumerate(p):
        out[b] = a
    return bytes(out)


def act(cols, word):
    out = bytes(range(len(cols[0])))
    for p in word:
        out = out.translate(cols[p])
    return out


def cycles(p):
    seen, chunks = set(), []
    for a,b in enumerate(p):
        if a == b or a in seen:
            continue
        chunk = []
        while a not in seen:
            seen.add(a)
            chunk.append(a)
            a = p[a]
        chunks.append(tuple(chunk))
    return sorted(chunks, key=lambda c: (len(c), c))


def signature(p):
    return tuple(map(len, cycles(p)))


def expand(size, chunks):
    out = bytearray(range(size))
    for chunk in chunks:
        for i,x in enumerate(chunk):
            out[chunk[i-1]] = x
    return bytes(out)


def compact(p, names=None):
    # A sparse permutation is the sorted list of its directed edges.
    if names is None:
        names = range(len(p))
    return tuple(sorted((names[a], names[b]) for a,b in enumerate(p) if a != b))


def mine(cols, trail):
    pool, seeds, cost, seen = {}, {}, Counter(), set()
    identity = bytes(range(256))

    def save(p, word, keep):
        if not word or p == identity:
            return
        if keep and (p not in pool or len(word) < len(pool[p])):
            pool[p] = word
        if sum(x != y for x,y in enumerate(p)) <= 6:
            key = signature(p)
            if key not in seeds or len(word) < len(seeds[key]):
                seeds[key] = word

    for size in range(2, 2*len(cols)+1):
        for i in range(len(trail)-size+1):
            w = join(trail[i:i+size])
            if not w or w in seen:
                continue
            seen.add(w)
            p = act(cols, w)
            cost['sections'] += 1
            chunks = cycles(p)
            periods = {1}
            for d in sorted(set(map(len, chunks))):
                periods |= {lcm(d,e) for e in periods if lcm(d,e)*len(w) <= WORD}
            for e in sorted(periods):
                if e == 1:
                    save(p, w, True)
                    continue
                active = [c for c in chunks if e % len(c)]
                if not active:
                    continue
                k = sum(map(len, active))
                if k > 6 and e*len(w) > 64:
                    continue
                cost['powers'] += 1
                q = bytearray(identity)
                for c in active:
                    for j,a in enumerate(c):
                        q[a] = c[(j+e) % len(c)]
                save(bytes(q), join(w*e), e*len(w) <= 64)
            if len(seen) >= 2048:
                break
        if len(seen) >= 2048:
            break
    # Test interacting supports, prioritizing small, inexpensive effects.
    def weight(item):
        p,w = item
        return len(w)*sum(x != y for x,y in enumerate(p))
    sample = sorted(pool.items(), key=weight)[:256]
    items = [(p,w,inverse(p),sum(1 << i for i,j in enumerate(p) if i != j)) for p,w in sample]
    for (p,w,ip,u), (q,v,iq,s) in combinations(items, 2):
        if not u & s:
            continue
        cost['products'] += 1
        result = p.translate(q).translate(ip).translate(iq)
        save(result, join(w,v,w[::-1],v[::-1]), False)
        if cost['products'] >= 8192:
            break
    for key,w in seeds.items():
        assert signature(act(cols, w)) == key
    cost['pool'] = len(pool)
    cost['pool_symbols'] = sum(map(len, pool.values()))
    return seeds, dict(cost)


def lesson(shape, period, total, cost):
    # A type of permutation is a complete invariant under arbitrary
    # renaming. The action menu is closed under that same renaming.
    best = None
    for size in range(sum(shape), 7):
        base = bytes(range(size))
        actions = []
        for perm in permutations(range(size)):
            op = bytes(perm)
            cost['local_types'] += 1
            if signature(op) == shape:
                actions.append(op)
        seen = {()}
        todo = deque([(base, ())])
        while todo:
            state, route = todo.popleft()
            kind = signature(state)
            if kind and set(kind) == {period} and total % sum(kind) == 0:
                factor = len(route)*(total//sum(kind))
                if best is None or factor < best[0]:
                    best = (factor, route, state)
            for op in actions:
                cost['local_products'] += 1
                end = state.translate(pad_local(op))
                key = signature(end)
                if key not in seen:
                    seen.add(key)
                    todo.append((end, route+(op,)))
    return best


def pad_local(op):
    return op + bytes(256-len(op))


def prescribed(shape, period, total):
    if shape != (3,) or period != 2 or total % 4:
        return None
    terms = (expand(4, [(0,1,2)]), expand(4, [(0,3,2)]))
    return total//2, terms, expand(4, [(0,1),(2,3)])


class Cabinet:
    def __init__(self):
        self.plans, self.origins = {}, {}

    def derive(self, shape, period, total, counts):
        # Permit transfer to larger multiples with the same legal tiles.
        options = tuple(i for i in range(1,7) if total % i == 0)
        key = shape, period, options
        if key not in self.plans:
            plan = lesson(shape, period, total, counts)
            if plan:
                _, route, end = plan
                test = bytes(range(len(end)))
                for op in route:
                    assert signature(op) == shape
                    test = test.translate(pad_local(op))
                assert test == end
                self.plans[key] = route, end
            else:
                self.plans[key] = None
        if not self.plans[key]:
            return None
        route, end = self.plans[key]
        factor = len(route)*(total//sum(signature(end)))
        return factor, route, end


class Exhausted(Exception):
    pass


class Transport:
    def __init__(self, cols, seed, cost):
        self.cols, self.seed, self.cost = cols, seed, cost
        p = act(cols, seed)
        self.known, self.cache = {}, {}
        for perm, w in ((p,seed),(inverse(p),seed[::-1])):
            self.known[compact(perm)] = (w, ())
        self.front = deque(self.known)
        self.expanded = 0

    def neighbors(self, node):
        for q,col in enumerate(self.cols):
            yield q, tuple(sorted((col[x],col[y]) for x,y in node))

    def tick(self):
        if self.cost['expansions'] >= 200_000:
            raise Exhausted()
        self.cost['expansions'] += 1

    def find(self, target):
        if target in self.cache:
            return self.cache[target]
        # Keep a shared forward index for this effect, built lazily.
        while self.front and self.expanded < 8192 and target not in self.known:
            self.tick()
            self.expanded += 1
            node = self.front.popleft()
            w, stem = self.known[node]
            for q,nxt in self.neighbors(node):
                if nxt not in self.known:
                    self.known[nxt] = w, stem+(q,)
                    self.front.append(nxt)
        self.cost['max_forward'] = max(self.cost['max_forward'],len(self.known))
        paths = {target: ()}
        todo = deque([target])
        steps = 0
        while todo:
            x = todo.popleft()
            if x in self.known:
                w, stem = self.known[x]
                change = stem+paths[x][::-1]
                compiled = join(change[::-1],w,change)
                assert compact(act(self.cols, compiled)) == target
                self.cache[target] = compiled
                self.cost['transported'] += 1
                return compiled
            if steps >= 2048 or not self.front:
                break
            steps += 1
            self.tick()
            for q,nxt in self.neighbors(x):
                if nxt not in paths:
                    paths[nxt] = paths[x]+(q,)
                    todo.append(nxt)
            self.cost['max_reverse'] = max(self.cost['max_reverse'],len(paths))
        self.cache[target] = None
        return None


def deploy(cols, engine, route, end, goal):
    target = cycles(goal)
    tile = cycles(end)
    width = len(tile)
    assert width and len(target) % width == 0
    parts = []
    for offset in range(0,len(target),width):
        mapping = {}
        for old,new in zip(tile,target[offset:offset+width],strict=True):
            mapping.update(zip(old,new,strict=True))
        spare = (z for z in range(len(goal)) if z not in set(mapping.values()))
        for i in range(len(end)):
            if i not in mapping:
                mapping[i] = next(spare)
        block = []
        for op in route:
            w = engine.find(compact(op, mapping))
            if w is None:
                return None,'orbit'
            block.append(w)
        reduced = join(*block)
        assert compact(act(cols, reduced)) == compact(end, mapping)
        parts.append(reduced)
    w = join(*parts)
    assert act(cols,w) == goal
    return w, 'length' if len(w)>WORD else 'ok'


def compile_board(cols, seeds, requests, budget, memory, mode='live', omit=()):
    cost, engines, out, trials = Counter(), {}, {}, []
    for p,goal in requests:
        family = signature(goal)
        assert len(set(family)) == 1
        key = family[0], sum(family)
        candidates = []
        for shape,w in seeds.items():
            if shape == omit:
                continue
            plan = prescribed(shape,*key) if mode == 'direct' else memory.derive(shape,*key,cost)
            if plan:
                factor, route, end = plan
                candidates.append((len(w)*factor, shape, route, end))
        for estimate,shape,route,end in sorted(candidates)[:4]:
            if shape not in engines:
                engines[shape] = Transport(cols, seeds[shape], cost)
            try:
                word, status = deploy(cols, engines[shape], route, end, goal)
            except Exhausted:
                trials.append((p,shape,'expansions',None))
                break
            if status == 'ok' and len(word)>budget:
                status = 'budget'
            trials.append((p,shape,status,None if word is None else len(word)))
            if status == 'ok':
                budget -= len(word)
                out[p] = dict(shape=shape, word=word, recipe=[list(op) for op in route],
                              effect=list(end), estimate=estimate)
                break
    cost['forward_nodes'] = sum(len(t.known) for t in engines.values())
    cost['cache_symbols'] = sum(len(w) for t in engines.values() for w in t.cache.values() if w)
    return out, trials, dict(cost)
