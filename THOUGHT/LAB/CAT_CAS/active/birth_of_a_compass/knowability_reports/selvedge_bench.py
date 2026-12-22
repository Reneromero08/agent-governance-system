"""Meters, immutable workloads and independent analytic certificate design.

FRAME: readout
OFF-FRAME: scalar cost returned on ordered binary trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_selvedge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discovering which substitutions preserve experimental cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from itertools import groupby, combinations, product
from pathlib import Path
from hashlib import sha256

from wicker_bench import git, REV, BASE, sample
from selvedge import short, grow, fill, compile_model


def blocks():
    names = git('ls-tree', '-rz', '--name-only', REV, '--', BASE).decode().split(chr(0))
    for kind, paths in [('ink',[p for p in names if p.endswith('.png')]),
                        ('source',[p for p in names if p.endswith('.py')
                                   and str(Path(p).parent) == BASE+'knowability_reports'])]:
        for j,p in enumerate(sorted(paths,key=lambda p:sha256(p.encode()).digest())[16:24],16):
            raw = git('show', REV+':THOUGHT/LAB/'+p)
            word = ''.join(f'{x:016b}'[::-1] for x in sample(kind,j,raw)[:32])
            yield [p, sha256(raw).hexdigest(), word]


def balanced(w):
    if len(w) == 1:
        return w
    m = len(w)//2
    return balanced(w[:m])+balanced(w[m:])+'+'


def physical(name, tree):
    if name != 'bisect':
        m = int(name[-1])
        return sum((len(list(g))+m-1)//m for k,g in groupby(tree.replace('+','')) if k=='1')
    stack = []
    for x in tree:
        if x in '01':
            stack.append((int(x), 1, None))
        else:
            b, a = stack.pop(), stack.pop()
            stack.append((a[0]+b[0], a[1]+b[1], (a,b)))
    def count(node):
        total, n, children = node
        if total in (0,n):
            return 0
        return 1+sum(map(count, children))
    root, = stack
    return 1+count(root)


class Meter:
    def __init__(self, name):
        self.name, self.memo, self.size = name, {}, 0

    def read(self, tree):
        if tree not in self.memo:
            self.size += (len(tree)+1)//2
            assert self.size <= 5000000 and len(self.memo) < 100000
            self.memo[tree] = physical(self.name, tree)
        return self.memo[tree]


class Law:
    def __init__(self, name):
        self.m = 0 if name=='bisect' else int(name[-1])
        self.bound = self.m**2+self.m if self.m else 3

    def leaf(self, x):
        return ((x,x,x), x) if self.m else (x,1)

    def join(self, a, b):
        if not self.m:
            return (a,-1) if a == b != 2 else (2,0)
        p,q,r = a
        s,t,u = b
        x = (p+s)%self.m if r else p
        y = (q+t)%self.m if u else t
        return (x,y,r*u), -int(q>0 and s>0 and q+s<=self.m)

    def run(self, tree):
        stack = []
        for x in tree:
            if x in '01':
                stack.append(self.leaf(int(x)))
            else:
                (b,v),(a,u) = stack.pop(),stack.pop()
                state, toll = self.join(a,b)
                stack.append((state, u+v+toll))
        out, = stack
        return out

    def representatives(self):
        d = {self.leaf(i)[0]:str(i) for i in range(2)}
        while True:
            last = d.copy()
            for (a,x),(b,y) in product(last.items(), repeat=2):
                k, _ = self.join(a,b)
                t = x+y+'+'
                if k not in d or short(t) < short(d[k]):
                    d[k] = t
            if d == last:
                assert len(d) == self.bound
                return sorted(d.values(), key=short)


def direct(law, buy):
    reps = law.representatives()
    states = {law.run(r)[0]:j for j,r in enumerate(reps)}
    def label(t):
        return states[law.run(t)[0]]
    def difference(t,c):
        return law.run(fill(c,t))[1]-law.run(t)[1]

    tests, covers = [], {}
    pending = set(combinations(range(len(reps)), 2))
    while pending:
        for c,_ in grow(tests,reps):
            if c not in covers:
                v = [difference(r,c) for r in reps]
                covers[c] = {(j,k) for j,k in combinations(range(len(reps)),2) if v[j]!=v[k]}
        c = min(covers, key=lambda u:(-len(pending & covers[u]), short(u)))
        assert pending & covers[c]
        pending -= covers[c]
        tests.append(c)

    # Only paid readings enter the certificate. Check every pair of
    # representatives once, reusing earlier readings when possible.
    def check(t,c):
        assert buy(fill(c,t))-buy(t) == difference(t,c)
    for j,k in combinations(range(len(reps)),2):
        c = next(u for u in tests if (j,k) in covers[u])
        check(reps[j],c)
        check(reps[k],c)
    def classify(t):
        j = label(t)
        if t not in reps:
            todo = {tuple(sorted((j,k))) for k in range(len(reps)) if k!=j}
            while todo:
                c = min(tests, key=lambda u:(-len(todo & covers[u]), short(u)))
                check(t,c)
                # Each distinct alternative has a measured conflicting delta.
                for a,b in sorted(todo & covers[c]):
                    check(reps[b if a==j else a], c)
                todo -= covers[c]
        return j
    return dict(reps=reps, tests=tests, model=compile_model(reps,classify,buy), events=[])
