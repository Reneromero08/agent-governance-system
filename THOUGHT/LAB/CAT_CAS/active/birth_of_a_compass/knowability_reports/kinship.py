"""Learn local sensors and admissible configurations from previous calibrations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_kinship.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering shorter sensors and revising relational constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible switches with unbounded stacks, no hardware claim
"""
from collections import Counter,defaultdict
from itertools import combinations,permutations,product

from rotor import learn


class Conflict(Exception):
    pass


def templates(k):
    for size in range(k,4):
        for w in product(range(k),repeat=size):
            if len(set(w)) == k:
                yield w


def bind(w,args):
    return tuple(args[i] for i in w)


class Instrument:
    def __init__(self,k):
        self.words = tuple(templates(k))
        self.seen = set()
        self.selected = ()
        self.rows = {}

    def example(self,args,label,read):
        values = tuple(read(bind(w,args)) for w in self.words)
        self.seen.add((values,label))

    def synthesize(self):
        # Each outcome vector must be a function of the class and vice versa.
        for size in range(1,len(self.words)+1):
            for cols in combinations(range(len(self.words)),size):
                rows = {(tuple(values[i] for i in cols),label)
                        for values,label in self.seen}
                if len(rows) == len(dict(rows)) == len({v for _,v in rows}):
                    self.selected = tuple(self.words[i] for i in cols)
                    self.rows = dict(rows)
                    return
        raise Conflict('no separating instrument')

    def restrict(self,args,options,read):
        alternatives = [(k,v) for k,v in self.rows.items() if v in options]
        for i,w in enumerate(self.selected):
            if len(alternatives) < 2:
                break
            if len({k[i] for k,_ in alternatives}) > 1:
                obs = read(bind(w,args))
                alternatives = [(k,v) for k,v in alternatives if k[i]==obs]
        if len(alternatives) != 1:
            raise Conflict('unknown sensor response',args)
        return alternatives[0][1]


def roles(table,n):
    def kind(a,b):
        c = table[a,b]
        return '-' if c is None else '=' if c==b else '*'
    return {(a,b):kind(a,b)+kind(b,a) for a,b in permutations(range(n),2)}


def signatures(t,n):
    return [Counter(t[a,b] for b in range(n) if b != a) for a in range(n)]


class Student:
    def __init__(self):
        self.pair = Instrument(2)
        self.name = Instrument(3)
        self.allowed = defaultdict(set)
        self.links = set()
        self.inverse = self.covariant = self.equal_counts = True
        self.lessons = 0

    def describe(self):
        return dict(lessons=self.lessons,pair=self.pair.selected,name=self.name.selected,
                    pair_map=sorted(self.pair.rows.items()),name_map=sorted(self.name.rows.items()),
                    triangles=sorted((a,b,c) for (a,b),cs in self.allowed.items() for c in cs),
                    links=sorted(self.links),inverse=self.inverse,covariant=self.covariant,
                    equal_counts=self.equal_counts,
                    signatures=[len(self.pair.seen),len(self.name.seen)])

    def study(self,n,read):
        table,work = learn(n,read)
        t = roles(table,n)
        sig = signatures(t,n)
        for a,b in permutations(range(n),2):
            self.pair.example((a,b),t[a,b],read)
            for c in range(n):
                if c in (a,b):
                    continue
                self.allowed[t[a,b],t[b,c]].add(t[a,c])
                if t[a,b][0] == '*':
                    self.name.example((a,b,c),table[a,b] == c,read)
        for a in range(n):
            moves = {b:c for (x,b),c in table.items() if a==x and c not in (None,b)}
            for b,c in moves.items():
                self.links.add((t[a,c],t[b,c]))
                self.inverse &= moves.get(c) == b
                self.equal_counts &= sig[b] == sig[c]
            for b,x in permutations(moves,2):
                self.covariant &= t[b,x] == t[moves[b],moves[x]]
        self.pair.synthesize()
        self.name.synthesize()
        self.lessons += 1
        return table,dict(work)

    def infer_roles(self,n,read,mode,work):
        t = {}
        labels = set(self.pair.rows.values())
        for x in range(1,n):
            domains = {p:labels.copy() for p in range(x)}
            while domains:
                def loss(p):
                    # Worst residual number of alternatives over pivot outcomes.
                    work['pivot_scores'] += 1
                    return max(sum(len(d & self.allowed.get((r,t[p,q]),frozenset()))
                                   for q,d in domains.items() if q != p)
                               for r in domains[p])
                p = next((q for q,d in domains.items() if len(d)==1),None)
                if p is None:
                    p = next(iter(domains)) if mode in ('plain','no_triangles') else min(domains,key=loss)
                options = domains.pop(p)
                work['deduced' if len(options)==1 else 'asked'] += 1
                r = self.pair.restrict((x,p),options,read)
                t[x,p],t[p,x] = r,r[::-1]
                if mode != 'no_triangles':
                    for q,d in domains.items():
                        before = len(d)
                        d.intersection_update(self.allowed.get((r,t[p,q]),frozenset()))
                        work['pruned'] += before-len(d)
                        if not d:
                            raise Conflict('empty role',x,p,q,r,t[p,q])
        for a,b,c in permutations(range(n),3):
            work['checks'] += 1
            if t[a,c] not in self.allowed.get((t[a,b],t[b,c]),()):
                raise Conflict('novel triangle',a,b,c,t[a,b],t[b,c],t[a,c])
        return t

    def solve(self,n,read,mode,work):
        if not self.lessons:
            raise Conflict('empty memory')
        t = self.infer_roles(n,read,mode,work)
        sig = signatures(t,n)
        table = {(a,a):a for a in range(n)}
        for a in range(n):
            pool = {}
            for b in range(n):
                if b == a:
                    continue
                kind = t[a,b][0]
                if kind != '*':
                    table[a,b] = b if kind=='=' else None
                    continue
                pool[b] = {c for c in range(n) if c not in (a,b)
                           and (t[a,c],t[b,c]) in self.links
                           and (not self.equal_counts or sig[b] == sig[c])}
                work['initial_images'] += len(pool[b])
            while pool:
                b = min(pool,key=lambda x:len(pool[x]))
                options = sorted(pool[b])
                for i,c in enumerate(options):
                    if i == len(options)-1:
                        work['forced_image'] += 1
                        break
                    work['tested_image'] += 1
                    ok = (read((a,b,a,c))==0 if mode == 'old_name'
                          else self.name.restrict((a,b,c),{False,True},read))
                    if ok:
                        break
                else:
                    raise Conflict('empty image',a,b)
                bindings = [(b,c),(c,b)] if self.inverse else [(b,c)]
                for u,v in bindings:
                    if v not in pool.get(u,()):
                        raise Conflict('invalid image',a,u,v)
                    table[a,u] = v
                    pool.pop(u)
                    for x,d in pool.items():
                        before = len(d)
                        d.discard(v)
                        if self.covariant and mode != 'no_covariance':
                            d.difference_update([y for y in d if t[u,x] != t[v,y]])
                        work['image_pruned'] += before-len(d)
        return table

    def acquire(self,n,read,mode='live',allow=True):
        work = Counter()
        trace = dict(work=work)
        try:
            return self.solve(n,read,mode,work),trace
        except Conflict as exc:
            trace['conflict'] = exc.args
            if not allow or self.lessons >= 2:
                return None,trace
            table,trace['lesson'] = self.study(n,read)
            trace['memory'] = self.describe()
            return table,trace
