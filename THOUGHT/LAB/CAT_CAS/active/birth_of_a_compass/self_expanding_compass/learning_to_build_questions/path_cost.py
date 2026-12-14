"""Measure the structure left when an earlier decision is made redundant.

FRAME: bridge
CONSTRUCTION INPUTS: solved public tables, population counts and earlier programs
VERIFICATION INPUTS: direct play and exact comparisons, no current instance at construction
CARRIER: catalytic_tape
REPRO: python -B run_path.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict the cost of rewriting an inherited question tree
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from functools import cache
from random import Random
from probe_history import check,ident
from compose_probe import Instrument,fuse,predict
from deploy_menu import build


def trace_table(tree,n):
    traces = [None]*n
    forks = []
    def visit(node,trail):
        if type(node) is int:
            check(0<=node<n and traces[node] is None,'Bad terminal')
            traces[node] = tuple(trail)
            return node
        word,branches = node
        left,right = (visit(dict(branches)[v],trail+[(tuple(word),v)]) for v in (0,1))
        forks.append((left,right))
        return n+len(forks)-1
    check(visit(tree,[])==2*n-2 and len(forks)==n-1 and all(traces),'Incomplete tree')
    return traces,forks


def inherit(columns,limit,prior):
    result = build(columns,True,limit,prior,'revised')
    check(not result['unresolved'],'Parent still unresolved')
    return result


class Model:
    def __init__(self,columns,counts,limit,prior,tree):
        self.t = columns
        self.q = Instrument(columns,True)
        self.w = counts
        self.n = len(counts)
        self.limit = limit
        self.full = (1<<self.n)-1
        self.op = prior[3][1]
        self.law = tuple(prior[1])
        self.tree = tree
        check(self.n==self.q.n and all(type(x) is int and x>0 for x in counts),'Counts')
        self.traces,self.forks = trace_table(tree,self.n)
        self.old = sum(w*len(t) for w,t in zip(counts,self.traces,strict=True))
        self.mass = sum(counts)
        self.log = {}
        self.probes = 0

    def mask(self,word):
        indexes = iter(word)
        z = self.q.atoms[next(indexes)]
        for j in indexes:
            z = fuse(self.op,z,self.q.atoms[j],self.full)
        return z

    def features(self,word):
        # Count events under each answer to the new observation. No edited
        # plan is built, no row is played and no target label is read here.
        self.probes += 1
        mask = self.mask(word)
        if mask in (0,self.full):
            return None
        if mask in self.log:
            return self.log[mask]
        single = dual = singles = double = tallest = 0
        for side in (mask,self.full^mask):
            mass = [w if side>>i&1 else 0 for i,w in enumerate(self.w)]
            height = [0]*self.n
            for left,right in self.forks:
                a,b = mass[left],mass[right]
                mass.append(a+b)
                h = max(height[left],height[right])
                if a and b:
                    dual += fee(self.law,a,b)
                    double += 1
                    h += 1
                elif a or b:
                    single += fee(self.law,a+b,0)
                    singles += 1
                height.append(h)
            tallest = max(tallest,1+height[-1])
        x = ((self.mass,single,dual,singles,double),tallest)
        self.log[mask] = x
        return x

    def proposals(self,code):
        anchor,select,reverse = code
        # Build a new joint observation out of actual button sets on one
        # of the old paths, in either direction.
        def key(i):
            w = self.w[i]
            d = len(self.traces[i])
            return (1,d,w,w*d,w*(d+self.w[i].bit_length()-self.mass.bit_length()))[anchor]
        i = max(range(self.n),key=key)
        path = self.traces[i]
        pool = set()
        for taps,v in path[::-1] if reverse else path:
            if select<2 and v!=select:
                continue
            if not pool.issuperset(taps):
                pool.update(taps)
                yield tuple(sorted(pool))

    def propose(self,mode,script):
        if mode=='random':
            rng = Random(3739+self.n)
            for _ in range(self.limit):
                yield tuple(sorted(rng.sample(range(self.q.width),rng.randint(1,self.q.width))))
        elif mode=='all':
            yield tuple(range(self.q.width))
        elif mode=='silent':
            i = max(range(self.n),key=self.w.__getitem__)
            yield tuple(j for j,c in enumerate(self.t) if c[i]==0)
        elif mode=='prefix':
            for i in range(1,min(self.q.width,self.limit)+1):
                yield tuple(range(i))
        elif mode=='previous':
            return
        else:
            check(mode=='reader','Unknown constructor')
            yield from self.proposals(script)

    def choose(self,code,mode='reader'):
        coeff = [v-1 for v in code[:5]]
        seq = list(self.propose(mode,code[5:]))
        check(len(seq)<=self.limit,'Proposal cap')
        best = (0,0,(),0)
        prices = []
        for word in seq:
            info = self.features(word) if word else None
            if info is None:
                continue
            x,height = info
            difference = sum(a*b for a,b in zip(coeff,x,strict=True))
            prices.append([word,x,height,difference])
            if height<=self.limit:
                best = min(best,(difference,len(word),word,height))
        predicted,_,query,depth = best
        return dict(query=query,change=predicted,depth=depth,offers=len(seq),
                    visits=2*len(self.forks)*len(prices),record=prices)


@cache
def fee(law,a,b):
    sizes = (a,b) if b else (a,)
    return predict(law,sizes,[0]*len(sizes))


def execute(model,word):
    # Change the program without consulting the price estimate. For each
    # possible root answer, remove incompatible leaves and contract forced
    # decisions. Leaves are row identifiers. They never identify the live row.
    if not word:
        return model.tree
    def keep(node,value):
        if type(node) is int:
            return node if int(any(model.t[j][node] for j in word))==value else None
        probe,edges = node
        live = [(a,x) for a,child in edges if (x:=keep(child,value)) is not None]
        if not live:
            return None
        if len(live)==1:
            return live[0][1]
        return [probe,live]
    tree = [word,[(b,keep(model.tree,b)) for b in (0,1)]]
    check(all(x is not None for b,x in tree[1]),'Trivial promotion')
    return tree


def play(columns,tree):
    # Independent row simulation. No old paths or forecast handles.
    costs = []
    for i,row in enumerate(zip(*columns,strict=True)):
        node = tree
        steps = 0
        while type(node) is not int:
            q,edges = node
            check(len(q)==len(set(q))>0 and min(q)>=0 and max(q)<len(row),'Illegal purchase')
            node = dict(edges)[int(max(row[k] for k in q))]
            steps += 1
        check(node==i,'Wrong row')
        costs.append(steps)
    return costs


def price(costs,weights):
    return sum(c*w for c,w in zip(costs,weights,strict=True))


def confirm(model,choice):
    tree = execute(model,choice['query'])
    bill = play(model.t,tree)
    check(price(bill,model.w)==model.old+choice['change'] and max(bill)<=model.limit,
          'Incorrect price or deadline')
    if choice['query']:
        check(choice['depth']==max(bill),'Incorrect depth')
    return bill,ident(tree)
