"""Induce a residual value from small counterfactual decisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_tally.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving recursive decision costs from self-generated subproblems
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim
"""
from collections import Counter, deque
from functools import lru_cache
from itertools import combinations, product
from random import Random


def members(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


def encode(bits):
    return sum(1 << i for i,b in enumerate(bits) if b)


def close(seed,cols,limit,reverse,work):
    words = {seed:()}
    todo = deque([seed])
    while todo:
        row = todo.popleft()
        w = words[row]
        if len(w) == limit:
            continue
        for i,c in enumerate(cols):
            work['probe_products' if reverse else 'action_products'] += 1
            nxt = bytes(row[x] for x in c) if reverse else bytes(c[x] for x in row)
            if nxt not in words:
                assert len(words)<2048
                words[nxt] = (i,)+w if reverse else w+(i,)
                todo.append(nxt)
    return words


def fibers(n,rows):
    parts = {}
    for x in range(n):
        col = tuple(v >> x & 1 for v in rows)
        parts[col] = parts.get(col,0) | (1 << x)
    return tuple(parts.values())


class Game:
    def __init__(self,cols,lamp,goal,radius):
        self.n = n = len(goal)
        self.full = (1 << n)-1
        self.acquisition = Counter()
        self.actions = close(bytes(range(n)),cols,4096,False,self.acquisition)
        probes = close(lamp,cols,radius,True,self.acquisition)
        self.probes = {encode(k):w for k,w in probes.items()}
        self.finish = {}
        fixed = {}
        for g,w in self.actions.items():
            self.finish.setdefault(encode(y == goal[x] for x,y in enumerate(g)),w)
            fixed.setdefault(encode(y == x for x,y in enumerate(g)),w)
        self.rows = {'action':tuple(self.finish),'lamp':tuple(self.probes),
                     'fixed':tuple(fixed),'point':tuple(1<<x for x in range(n))}
        self.lenses = {'point':self.rows['point']}
        self.acquisition.update(actions=len(self.actions),responses=len(probes),
                        stored=sum(map(len,self.actions.values()))+sum(map(len,probes.values())))
        self.labels = Counter()

    def lens(self,key):
        if key not in self.lenses:
            self.lenses[key] = fibers(self.n,self.rows[key])
            self.acquisition['column_bits'] += self.n*len(self.rows[key])
        return self.lenses[key]

    def terminal(self,S):
        return next((w for v,w in self.finish.items() if not S & ~v),None)

    def splits(self,S):
        for v,w in self.probes.items():
            if S & v and S & ~v:
                yield S & v,S & ~v,w

    def scenarios(self,seed):
        rng = Random(seed)
        seen = {}
        for _ in range(64):
            size = rng.randrange(1,min(8,self.n)+1)
            seen[sum(1<<x for x in rng.sample(range(self.n),size))] = None
        groups = fibers(self.n,self.rows['lamp'])
        for k in range(1,min(len(groups),4)+1):
            for subset in combinations(groups,k):
                s = sum(subset)
                if s.bit_count() <= 8:
                    seen[s] = None
        return tuple(seen)

    def exact(self):
        @lru_cache(None)
        def rec(s):
            assert s.bit_count() <= 8
            self.labels['subgames'] += 1
            if self.terminal(s) is not None:
                return 0
            return min((1+max(rec(a),rec(b)) for a,b,w in self.splits(s)),default=self.n+1)
        return rec


def syntax():
    # A fixed syntax order unrelated to the observed games.
    keys = ('point','action','lamp','fixed')
    candidates = list(product(keys,(0,1),('min','max'),(0,1),keys))
    Random(921319).shuffle(candidates)
    return sorted(candidates,key=lambda e:e[-1]!='point')


class Value:
    def __init__(self,game,cost):
        self.g,self.cost = game,cost
        self.count = lru_cache(None)(self.count)
        self.predict = lru_cache(None)(self.predict)

    def count(self,projection,s):
        self.cost['counts'] += 1
        if projection=='point':
            return s.bit_count()
        return sum(bool(s & cell) for cell in self.g.lens(projection))

    def predict(self,e,s):
        family,invert,op,bias,lens = e
        self.cost['evaluations'] += 1
        vals = (self.count(lens,s & (~x if invert else x)) for x in self.g.rows[family])
        return max(0,(min if op=='min' else max)(vals)-bias)


class Scholar:
    def __init__(self):
        self.all = syntax()
        self.live = [e for e in self.all if e[-1]=='point']
        self.expanded = False
        self.evidence = []
        self.spent = Counter()

    def filter(self,candidates,corrupt=False):
        for v,s,y in self.evidence:
            z = (y+1)%(s.bit_count()+1) if corrupt else y
            candidates = [e for e in candidates if v.predict(e,s)==z]
        return candidates

    def challenge(self,game,seed):
        sample = game.scenarios(seed)
        exact = game.exact()
        val = Value(game,self.spent)
        used,log = set(),[]
        for _ in range(24):
            if not self.live:
                break
            lead = self.live[0]
            def pressure(s):
                # Challenge inconsistent continuations even when all surviving
                # explanations make exactly the same local prediction.
                labels = Counter(val.predict(e,s) for e in self.live)
                bellman = (0 if game.terminal(s) is not None else
                           min((1+max(val.predict(lead,a),val.predict(lead,b))
                                for a,b,w in game.splits(s)),default=game.n+1))
                disagreement = len(self.live)-max(labels.values())
                return int(val.predict(lead,s)!=bellman),disagreement
            (bad,gap),s = max(((pressure(s),s) for s in sample if s not in used),
                              default=((0,0),0))
            if not bad and not gap:
                break
            used.add(s)
            y = exact(s)
            self.evidence.append((val,s,y))
            before = len(self.live)
            self.live = [e for e in self.live if val.predict(e,s)==y]
            if not self.live and not self.expanded:
                self.expanded = True
                self.live = self.filter(self.all)
            log.append(dict(on=s,rule=lead,expected=val.predict(lead,s),actual=y,
                            violated=bad,disagreement=gap,before=before,
                            after=len(self.live),expanded=self.expanded))
        return dict(questions=log,remaining=self.live,pricing=dict(game.labels),
                    samples=len(sample),work=dict(self.spent))


def solve(game,expr):
    if expr is None:
        return {'status':'no_rule'}
    work = Counter()
    values = Value(game,work)
    def value(s):
        return values.predict(expr,s)

    def build(s):
        work['nodes'] += 1
        w = game.terminal(s)
        if w is not None:
            return dict(act=w)
        choices = []
        for a,b,w in game.splits(s):
            work['options'] += 1
            l,r = value(a),value(b)
            choices.append((max(l,r),l+r,len(w),w,a,b))
        if not choices:
            raise LookupError(s)
        _,_,_,w,a,b = min(choices)
        return dict(ask=w,children=[build(b),build(a)])

    # Every count is monotone. The same bound on discarded classes
    # survives min, max and truncation. Check it on the entire carrier.
    base = all(value(v)==0 for v in game.finish)
    loss = max(min(values.count(expr[-1],v),values.count(expr[-1],game.full ^ v))
               for v in game.probes)
    price = value(game.full)
    try:
        tree = build(game.full)
    except LookupError as failure:
        return dict(status='wall',witness=failure.args[0],work=dict(work))
    return dict(status='plan',lower=base and loss<=1,zero=base,loss=loss,
                prediction=price,tree=tree,work=dict(work))
