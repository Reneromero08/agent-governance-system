"""Grow short experiments by register programs and challenge a mutable prior.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_weave.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, lifting learned experiments into reusable verification programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: changing partitions of reversible stacks, no hardware claim
"""
from collections import Counter
from itertools import combinations,product


def height(word,partition):
    stacks = {}
    for a in word:
        s = stacks.setdefault(partition[a],[])
        if s and s[-1] == a:
            s.pop()
        else:
            s.append(a)
    return sum(map(len,stacks.values()))


def hypotheses(k,p=(0,)):
    if len(p)==k:
        yield p
    else:
        for v in range(max(p)+2):
            yield from hypotheses(k,p+(v,))


def emit(code,names):
    cut,tokens = code
    left,right = [names[0]],[]
    for prev,new in zip(names,names[1:]):
        env = names[0],prev,new
        left.extend(env[i] for i in tokens[:cut])
        right.extend(env[i] for i in tokens[cut:])
    return tuple(left+right)


def predict(k,equal):
    return (0,)*k if equal else tuple(range(k))


class Library:
    def __init__(self,sensor):
        self.base = sensor.selected[0]
        self.responses = {r=='--':h[0] for h,r in sensor.rows.items() if r in ('--','==')}
        self.work = Counter()
        self.rejected = []
        self.valid = {}
        self.rules = {}
        self.candidates = []
        for length in range(3):
            for tokens in product(range(3),repeat=length):
                for cut in range(length+1):
                    code = cut,tokens
                    self.work['generated'] += 1
                    if emit(code,(0,1)) == self.base:
                        self.candidates.append(code)
        assert self.work['generated']<=100

    def acquire(self,equal):
        if equal in self.rules:
            return self.rules[equal]
        viable = []
        for code in sorted(self.candidates,key=lambda c:c not in self.rules.values()):
            for k in range(2,6):
                w = emit(code,tuple(range(k)))
                target = predict(k,equal)
                expected = height(w,target)
                if k==2:
                    assert self.responses[equal]==expected
                clash = None
                for p in hypotheses(k):
                    if p == target:
                        continue
                    self.work['simulations'] += 1
                    self.work['simulated_steps'] += len(w)
                    if height(w,p)==expected:
                        clash = p
                        break
                if clash:
                    self.rejected.append((equal,code,w,clash,expected))
                    break
            else:
                viable.append(code)
        if not viable:
            raise ValueError('no surviving program')
        self.valid[equal] = viable
        self.rules[equal] = viable[0]
        return viable[0]

    def design(self,group,equal):
        if len(group)==2:
            return tuple(group[i] for i in self.base),self.responses[equal]
        code = self.acquire(equal)
        local = emit(code,tuple(range(len(group))))
        return tuple(group[i] for i in local),height(local,predict(len(group),equal))

    def record(self):
        return dict(seed=self.base,candidates=self.candidates,rules=self.rules,valid=self.valid,
                    rejected=self.rejected,work=self.work)


def canonical(p):
    ids = {}
    return tuple(ids.setdefault(i,len(ids)) for i in p)


class Survey:
    def __init__(self,library,prior,read,pairs=False):
        self.library = library
        self.prior = prior
        self.read = read
        self.pairs = pairs
        self.parent = list(range(len(prior)))
        self.different = set()
        self.work = Counter()

    def publish(self,group,equal):
        roots = sorted(set(self.parent[i] for i in group))
        if not equal:
            assert len(roots)==len(group)
            self.different.update(combinations(roots,2))
            return
        if len(roots)<2:
            return
        assert all(p not in self.different for p in combinations(roots,2))
        joined = set(roots)
        self.parent = [roots[0] if x in joined else x for x in self.parent]
        self.different = {tuple(sorted((self.parent[x],self.parent[y])))
                          for x,y in self.different}
        self.work['joins'] += len(joined)-1

    def check(self,group,equal):
        if len(group)<2:
            return True
        word,expected = self.library.design(group,equal)
        self.work['predicted_steps'] += len(word)
        self.work['pooled' if len(group)>2 else 'pair'] += 1
        if self.read(word)==expected:
            self.publish(group,equal)
            return True
        self.work['failed'] += 1
        return False

    def locate(self,group,equal):
        # One bad relation exists. Keep that invariant through each split.
        while len(group)>2:
            cut = len(group)//2
            l,r = group[:cut],group[cut:]
            if not self.check(l,equal):
                group = l
            elif not self.check(r,equal):
                group = r
            else:
                # Both sides pass internally. Bisect the rectangle.
                for _ in range(2):
                    while len(l)>1:
                        mid = len(l)//2
                        if self.check(l[:mid]+r,equal):
                            l = l[mid:]
                        else:
                            l = l[:mid]
                    l,r = r,l
                group = l+r
        self.work['witnesses'] += 1
        self.publish(group,not equal)

    def run(self):
        n = len(self.prior)
        while True:
            reps = sorted(set(self.parent))
            edge = None
            for a,b in combinations(reps,2):
                self.work['edge_checks'] += 1
                if (a,b) not in self.different:
                    edge = a,b
                    break
            if edge is None:
                return canonical(self.parent)
            a,b = edge
            equal = self.prior[a]==self.prior[b]
            group = [a,b]
            if not self.pairs and self.work['pooled']+self.work['pair']<2*n*n:
                for x in reps:
                    if x in edge:
                        continue
                    if all((self.prior[x]==self.prior[y] and
                            tuple(sorted((x,y))) not in self.different)==equal for y in group):
                        group.append(x)
            if not self.check(group,equal):
                self.locate(group,equal)


class Learner:
    def __init__(self,library):
        self.library = library
        self.map = ()

    def inspect(self,n,read,mode='live'):
        prior = self.map if len(self.map)==n and mode!='blank' else tuple(range(n))
        task = Survey(self.library,prior,read,mode=='pair')
        self.map = task.run()
        return self.map,task.work
