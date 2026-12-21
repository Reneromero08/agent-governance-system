"""Fit joint movements and compile a restored question from each conflict.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_lantern.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating restored experiments from impossible joint actions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim
"""
from collections import Counter, deque
from itertools import combinations

from switchyard import join


class Cap(Exception):
    pass


def calibrate(device):
    paths = {0:()}
    pending = deque([0])
    table, lamps = {}, {}
    while pending:
        x = pending.popleft()
        for p in range(device.width):
            for a in paths[x]:
                device.move(a)
            assert device.address() == x
            if p == 0:
                lamps[x] = device.read()
            device.move(p)
            y = device.address()
            table[x,p] = y
            device.move(p)
            for a in reversed(paths[x]):
                device.move(a)
            assert device.address() == 0
            if y not in paths:
                paths[y] = paths[x]+(p,)
                pending.append(y)
    xs = range(len(paths))
    cols = tuple(bytes(table[x,p] for x in xs) for p in range(device.width))
    return cols, bytes(lamps[x] for x in xs)


def inverse(a):
    v = bytearray(len(a))
    for i,j in enumerate(a):
        v[j] = i
    return bytes(v)


def compose(a,b):
    return a.translate(b+bytes(256-len(b)))


def pair(x,y):
    return (x,y) if x < y else (y,x)


def mask(lamp):
    return sum(int(b) << i for i,b in enumerate(lamp))


def question(lamp, cols, w):
    for p in reversed(w):
        lamp = bytes(lamp[y] for y in cols[p])
    return lamp


class Joint:
    """On demand, build stabilizers along the starts actually constrained."""
    def __init__(self,cols,goal,work):
        self.goal, self.work = goal, work
        self.unit = bytes(range(len(goal)))
        self.generators = {():{a:(p,) for p,a in enumerate(cols) if a != self.unit}}
        self.paths = {}
        self.answers = {}

    def orbit(self,prefix,x):
        key = prefix+(x,)
        if key in self.paths:
            return self.paths[key]
        gens = self.generators[prefix]
        reach = {x:(self.unit,())}
        todo = deque([x])
        while todo:
            y = todo.popleft()
            u,w = reach[y]
            for g,v in gens.items():
                z = g[y]
                if z not in reach:
                    reach[z] = compose(u,g),join(w,v)
                    todo.append(z)
        self.work['orbit_points'] += len(reach)
        self.paths[key] = reach
        return reach

    def restrict(self,prefix,x,reach):
        key = prefix+(x,)
        if key in self.generators:
            return
        gens = {}
        back = {z:inverse(a) for z,(a,_) in reach.items()}
        for y,(a,w) in reach.items():
            for g,v in self.generators[prefix].items():
                self.work['products'] += 1
                if self.work['products'] > 2_000_000:
                    raise Cap('products')
                z = g[y]
                h = compose(compose(a,g),back[z])
                if h == self.unit:
                    continue
                word = join(w,v,reach[z][1][::-1])
                if h not in gens or len(word) < len(gens[h]):
                    gens[h] = word
                if len(gens) > 4096:
                    raise Cap('generators')
        self.generators[key] = gens
        self.work['generators'] += len(gens)
        self.work['generator_symbols'] += sum(map(len,gens.values()))

    def fit(self,starts):
        if starts in self.answers:
            return self.answers[starts]
        self.work['fits'] += 1
        prefix, effect, word = (), self.unit, ()
        for i,x in enumerate(starts):
            orbit = self.orbit(prefix,x)
            desired = effect.index(self.goal[x])
            if desired not in orbit:
                result = None,prefix+(x,)
                self.answers[starts] = result
                return result
            g,v = orbit[desired]
            effect,word = compose(g,effect),join(v,word)
            if i+1 < len(starts):
                self.restrict(prefix,x,orbit)
            prefix += (x,)
        assert all(effect[x] == self.goal[x] for x in starts)
        result = word,()
        self.answers[starts] = result
        return result

    def conflict(self,failed):
        for x in failed:
            less = tuple(y for y in failed if y != x)
            if self.fit(less)[0] is None:
                failed = less
        return failed


class Compass:
    def __init__(self,cols,lamp):
        self.cols, self.lamp = cols,lamp
        self.library = {mask(lamp):()}
        self.dist, self.front = {}, None

    def nearest(self,conflict):
        pairs = list(combinations(conflict,2))
        if not pairs:
            return None
        if self.front is None:
            self.front = [(x,y) for x,y in combinations(range(len(self.lamp)),2)
                          if self.lamp[x] != self.lamp[y]]
            self.dist = {e:0 for e in self.front}
        while True:
            found = [(self.dist[e],e) for e in pairs if e in self.dist]
            if found:
                return min(found)
            if not self.front:
                return None
            nxt = []
            for x,y in self.front:
                for col in self.cols:
                    self.work['pair_steps'] += 1
                    e = pair(col[x],col[y])
                    if e not in self.dist:
                        self.dist[e] = self.dist[x,y]+1
                        nxt.append(e)
            self.front = nxt

    def invent(self,d,e):
        x,y = e
        for bits,w in self.library.items():
            self.work['lookups'] += 1
            if len(w) == d and (bits >> x ^ bits >> y) & 1:
                if d:
                    self.work['earlier_hits' if bits in self.earlier else 'local_hits'] += 1
                return w
        assert d
        for p,col in enumerate(self.cols):
            z = pair(col[x],col[y])
            if self.dist.get(z) == d-1:
                w = (p,)+self.invent(d-1,z)
                bits = mask(question(self.lamp,self.cols,w))
                assert bits not in self.library and (bits >> x ^ bits >> y) & 1
                self.library[bits] = w
                self.new.append((w,e))
                return w
        raise AssertionError('missing parent')

    def build(self,states):
        w,failed = self.joint.fit(states)
        if w is not None:
            if len(w)>4096:
                raise Cap('leaf')
            return {'act':w}
        conflict = self.joint.conflict(failed)
        nearest = self.nearest(conflict)
        if nearest is None:
            self.impossible = conflict
            return None
        d,e = nearest
        if d>4096:
            raise Cap('probe')
        w = self.invent(d,e)
        lamp = question(self.lamp,self.cols,w)
        branches = []
        for b in (0,1):
            child = tuple(x for x in states if lamp[x] == b)
            assert 0 < len(child) < len(states)
            policy = self.build(child)
            if policy is None:
                return None
            branches.append(policy)
        return dict(ask=w,conflict=conflict,children=branches)

    def solve(self,goal):
        self.earlier = set(self.library)
        self.new,self.impossible,self.work = [],(),Counter()
        self.joint = Joint(self.cols,goal,self.work)
        answer = dict(status='ok')
        try:
            answer['tree'] = self.build(tuple(range(len(goal))))
            if self.impossible:
                answer.update(status='wall',witness=self.impossible)
        except Cap as e:
            answer.update(status='cap',limit=str(e))
        return dict(answer,new=self.new,work=dict(self.work),pairs=len(self.dist),
                    cache=len(self.library),symbols=sum(map(len,self.library.values())))
