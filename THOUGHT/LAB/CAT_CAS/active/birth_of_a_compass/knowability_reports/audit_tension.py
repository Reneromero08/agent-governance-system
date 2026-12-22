"""Verify LP certificates without the solver and price all competing trees.

FRAME: readout
OFF-FRAME: exact price of missing joint information in archived banks
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_tension.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, separate decision necessity from failure to certify
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software evidence on fixed aggregate records
"""
from collections import Counter
from functools import lru_cache

from tension import (KEYS,PIN,PLAN,ROOT,pack,seal,packet,monotonic,process_time,F,
                     decode,positive,dual_bound,deletions,json,sys,digest)
from marquetry import TRI,FORMS,CELLS,mass,moments,error

BOUNDS = '0de2bdfb9c2617c572e4f5d9c543e7f446b7da5502698c87ee81eb5c04fb1040'
SPLITS = {t:[((t^(1<<j),b^(1<<j)),b) for j in range(8) if t>>j&1
             for b in range(t+1) if b&t==b and b>>j&1] for t in TRI}
CHILD = [[ [((1<<i|1<<j,a<<i),(1<<i|1<<j,a<<i|1<<j))
            for j in range(8) if j!=i] for a in (0,1)] for i in range(8)]


def price(values):
    return min(sum(min(values[a]+values[b] for a,b in row) for row in root) for root in CHILD)


def local(known,m,total):
    left,right = 0,total[m]
    for b in range(m+1):
        if b&m==b:
            seq = FORMS[m,b]
            offset = sum(known[k]*s for k,s in seq[:-1])
            size = mass(total,m,b)
            u,v = (-offset,size-offset) if seq[-1][1]==1 else (offset-size,offset)
            left,right = max(left,u),min(right,v)
    assert left<=right
    return left,right


class Prices:
    def __init__(self,inv,initial):
        self.total = moments(inv)
        self.base = {c:(mass(self.total,*c),mass(initial,*c)) for c in CELLS}
        self.unsplit = {c:error(*v) for c,v in self.base.items()}
        self.branches = {}
        for m in TRI:
            splits = []
            for c,b in SPLITS[m]:
                seq = FORMS[m,b]
                offset = sum(initial[k]*s for k,s in seq[:-1])
                splits.append((c,mass(self.total,m,b),offset,seq[-1][1]))
            self.branches[m] = splits

    @lru_cache(maxsize=512)
    def marginal(self,m,v):
        out = []
        for c,a,d,s in self.branches[m]:
            n,p = self.base[c]
            y = d+s*v
            out.append((c,error(a,y)+error(n-a,p-y)))
        return out

    def ready(self,known):
        best = self.unsplit.copy()
        for m in TRI:
            if m in known:
                for c,v in self.marginal(m,known[m]):
                    best[c] = min(best[c],v)
        return best

    def evaluate(self,best,law):
        costs = best.copy()
        for m,q in law.items():
            for c,v in self.marginal(m,q):
                costs[c] = min(costs[c],v)
        return price(costs)

    def compare(self,best,left,right):
        # At one pair of possible laws compare (1) independent trees,
        # (2) a common tree with separate rates and (3) one fixed predictor.
        independent = self.evaluate(best,left)+self.evaluate(best,right)
        common = {c:v*2 for c,v in best.items()}
        for m,q in left.items():
            for (c,a),(d,b) in zip(self.marginal(m,q),self.marginal(m,right[m]),strict=True):
                assert c==d
                common[c] = min(common[c],a+b)
        structure = price(common)
        fixed = 2*self.evaluate(best,{m:F(a+right[m],2) for m,a in left.items()})
        assert independent<=structure<=fixed
        return structure-independent,fixed-independent


def audit(case,prior,cert,calc,stats):
    inv = case['inventory']
    assert set(map(int,cert))==set(TRI)-set(prior)
    exact,intervals,witnesses = prior.copy(),{},[]
    for t,duo in cert.items():
        m = int(t)
        local_bounds = local(prior,m,calc.total)
        endpoints = list(local_bounds)
        feasible = []
        for i,item in enumerate(duo):
            if 'error' in item:
                stats['solver_fail'] += 1
                continue
            sign = 1-2*i
            price_bound = dual_bound(decode(item['dual']),prior,inv,m,sign)
            assert str(price_bound)==item['bound']
            if sign*(price_bound-local_bounds[i])>0:
                endpoints[i] = price_bound
            stats['bounds'] += 1
            if item['primal'] is None:
                stats['primal_fail'] += 1
            else:
                w = positive(decode(item['primal']),prior,inv)
                assert sign*(w[m]-endpoints[i])>=0
                feasible.append(w)
                stats['sharp'] += int(w[m]==endpoints[i])
        assert endpoints[0]<=endpoints[1]
        if endpoints[0]==endpoints[1]:
            exact[m] = endpoints[0]
        else:
            intervals[m] = endpoints
        if len(feasible)==2:
            witnesses.append((m,*feasible))
    best = calc.ready(exact)
    high = price(best)
    cheap = best.copy()
    for m,sides in intervals.items():
        for v in sides:
            for c,z in calc.marginal(m,v):
                cheap[c] = min(cheap[c],z)
    low = price(cheap)
    assert low<=high
    result = dict(lost=len(cert),free=len(intervals),slack=str(high-low))
    if high==low:
        return dict(result,outcome='known',price=str(high))
    if len(intervals)==1:
        m,(a,b) = next(iter(intervals.items()))
        _,gap = calc.compare(best,{m:a},{m:b})
        if gap==0:
            return dict(result,outcome='common',midpoint=str(calc.evaluate(best,{m:F(a+b,2)})))
    rate = None
    for m,l,r in witnesses:
        tree,fixed = calc.compare(best,l,r)
        if tree>0:
            return dict(result,outcome='tree',witness=m,gap=str(tree))
        if fixed>0:
            rate = dict(result,outcome='forecast',witness=m,gap=str(fixed))
    return rate or dict(result,outcome='open')


def rejection(prior,inventory):
    # This purported law violates a box constraint, even before summation.
    try:
        positive([1,-1]+[0]*255,prior,inventory)
    except AssertionError:
        return True
    raise AssertionError('bad bank was admitted')


def main(mode):
    assert __debug__ and mode in ('record','check')
    start = monotonic()
    raw = (ROOT/'tension_bounds.json').read_bytes()
    assert digest(raw)==BOUNDS
    certs = json.loads(raw)
    assert certs['pin']==PIN and certs['plan']==PLAN
    data = packet()
    result = dict(bounds=BOUNDS)
    for key in KEYS:
        stats = Counter()
        cases = []
        for j,(case,cert) in enumerate(zip(data[key],certs[key],strict=True)):
            prior = {int(k):v for k,v in case['initial'].items()}
            assert rejection(prior,case['inventory'])
            calc = Prices(case['inventory'],prior)
            tests = dict(deletions(case))
            assert tests.keys()==cert.keys()
            outcomes = {tag:audit(case,known,cert[tag],calc,stats) for tag,known in tests.items()}
            # Separate check after certification on the archived full table.
            actual = F(case['arms']['fixed']['decision']['price'])
            for entry in outcomes.values():
                if entry['outcome']=='known':
                    assert F(entry['price'])==actual
            cases.append(outcomes)
            calc.marginal.cache_clear()
            if j%4==3:
                print(key,j+1,monotonic()-start,flush=True)
        result[key] = dict(cases=cases,stats=dict(stats))
        print(key,stats,flush=True)
        for kind in 'ms':
            print(kind,Counter(v['outcome'] for c in cases for t,v in c.items() if t.startswith(kind)),flush=True)
    seal('tension.json',pack(result)+b'\n',mode=='record')
    print('wall',monotonic()-start,'CPU',process_time())


if __name__=='__main__':
    main(sys.argv[1])
