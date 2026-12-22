"""Construct and check a finite cover of rival monotone histories.

FRAME: readout
OFF-FRAME: finite sign consequences of the learned accumulator under monotone readout ambiguity
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error juniper.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use learned coordinates to synthesize contradictions in competing history laws
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact mathematical source and archived software signs only
"""
from collections import defaultdict, Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import process_time

TOL = F(1,128)
EPS = F(1,2**24)
PIN = 'da89b71cfddee83afe2d7dd6a221bff8e935694f10106ab3da8e3b1d19bf4db1'


def load():
    raw = Path(__file__).with_name('hickory.holo').read_bytes()
    assert sha256(raw).hexdigest()==PIN
    data = json.loads(raw)['geometry']['coordinates']
    records = [(tuple(map(F,g)),y) for name in ('measured','disputed')
               for line in data[name]['log']
               for g,y in zip(line['g'],line['y'],strict=True)]
    a = data['found']
    winner, = a['history']['survivors']
    assert a['candidates'][winner]==[1,.5,-.5,1,2,'prefix']
    c = a['scores'][0]
    return records,tuple(map(F,c['C'])),tuple(map(F,c['D'])),data


def brackets(records):
    # Index by common first operand, second slot and orientation.
    best = defaultdict(dict)
    for idx,(g,y) in enumerate(records):
        active = [i for i,t in enumerate(g) if t]
        if len(active)!=2 or active[0]!=0:
            continue
        j = active[1]
        assert g[0]>0>g[j]
        levels = best[g[0]**2]
        old = levels.get((j,y))
        value = g[j]**2
        if old is None or (value<old[0] if y else value>old[0]):
            levels[j,y] = value,idx
    for x,levels in best.items():
        for i,j in combinations(sorted({k for k,y in levels}),2):
            for side in (0,1):
                if (i,side) in levels and (j,1-side) in levels:
                    p,a = levels[i,side]
                    q,b = levels[j,1-side]
                    yield x,i,j,side,p,q,a,b


def propose(left,right,pool,c,d):
    best = {}
    for x,i,j,side,p,q,a,b in pool:
        u = p/(1+(left if side else right)*x)
        denom = c[j]*(1+d[i]*u)-d[j]*c[i]*u
        if denom<=0:
            continue
        v = c[i]*u*(1+d[i]*u)/denom*(1+(1 if side else -1)*EPS)
        estimate = (v*(1+(left+right)*x/2)/q-1)/u
        merit = -estimate if side else estimate
        key = i,side
        if key not in best or merit>best[key][0]:
            best[key] = merit,(a,b,i,j,u,v,side)
    return [value[1] for key,value in sorted(best.items())]


def range_check(left,right,orders,records,d):
    # Enclose feasible histories. An order gives an affine half-plane.
    bounds = [[F(0),F(2)] for _ in d[:-1]]
    bounds[0] = [left,right]
    for a,b,i,j,u,v,side in orders:
        g,y = records[a]
        h,z = records[b]
        assert y==side and z==1-side and g[0]==h[0]>0 and 0<i<j<len(d)
        assert [k for k,t in enumerate(g) if t]==[0,i] and g[i]<0
        assert [k for k,t in enumerate(h) if t]==[0,j] and h[j]<0
        assert u>0 and v>0
        x,p,q = g[0]**2,g[i]**2,h[j]**2
        if side:
            assert u*(1+left*x)>=p
        else:
            assert u*(1+right*x)<=p
        lower = (v*(1+left*x)/q-1)/u
        upper = (v*(1+right*x)/q-1)/u
        if side:
            bounds[i][1] = min(bounds[i][1],upper)
        else:
            bounds[i][0] = max(bounds[i][0],lower)
    if any(a>b for a,b in bounds):
        return "excluded",bounds
    if all(t-TOL<=a<=b<=t+TOL for (a,b),t in zip(bounds,d)):
        return "certified",bounds
    return "open",bounds


def build(records,c,d,start):
    pool = list(brackets(records))
    pending = [("",F(0),F(2))]
    seen = set()
    ledger = []
    while pending:
        path,left,right = pending.pop()
        if len(ledger)>=4096 or process_time()-start>175:
            pending.append((path,left,right))
            break
        orders = propose(left,right,pool,c,d)
        new = {(i,j,u,v) for a,b,i,j,u,v,y in orders}
        if len(new|seen)>8192:
            pending.append((path,left,right))
            break
        seen.update(new)
        verdict,_ = range_check(left,right,orders,records,d)
        if verdict=="open" and len(path)<20:
            mid = (left+right)/2
            pending.extend([(path+"1",mid,right),(path+"0",left,mid)])
            verdict = "split"
        ledger.append((path,verdict,orders))
    return ledger,pending,len(pool),len(seen)


def source(h):
    rho = list(map(F,h['ret']))
    v = F(h['s'])**2*(1-rho[0])*rho[1]
    scale = v*rho[2]/F(h['rates'][0])**2
    c,d = [],[]
    for r,u in zip(rho[2:],h['rates'],strict=True):
        v *= r
        c.append(F(u)**2*scale/v)
        d.append((1-r)/v)
    return c,d


def archive(records,c,d):
    from math import isqrt
    # A station-specific alternative keeps the isolated response function
    # at every slot. Only preceding accumulation changes.
    def matches(g,y,r):
        scale = 1<<120
        history = F(1)
        low = high = 0
        for i,x in enumerate(g):
            value = c[i]*x*x/(history+d[i]*x*x)
            root = isqrt(value.numerator*scale**2//value.denominator)
            if x:
                low += root if x<0 else -root-1
                high += root+1 if x<0 else -root
            history += r[i]*x*x
        return low>0 if y else high<0
    assert all(matches(g,y,d) for g,y in records)
    dense = [(g,y) for g,y in records if sum(t!=0 for t in g)>2]
    assert all(not any(g[1:]) or g[0] for g,y in records)
    alternatives = []
    for i in range(1,len(d)-1):
        for shift in (-F(1,32),F(1,32)):
            r = d.copy()
            r[i] += shift
            assert 0<r[i]<2
            if all(matches(g,y,r) for g,y in dense):
                alternatives.append((i,str(shift)))
    print("old source signs, dense, indistinguishable single shifts",
          len(records),len(dense),alternatives)


def check(ledger,pending,records,estimate,h):
    c,d = source(h)
    assert len(c)==5 and all(0<r<2 for r in d)
    archive(records,c,d)
    frontier = {""}
    counts = Counter()
    hull = [[F(2),F(0)] for _ in d[:-1]]
    bad = set()
    true_seen = False
    worst = F(1)
    for path,verdict,orders in ledger:
        frontier.remove(path)
        denominator = 1<<len(path)
        left = F(2*int("0"+path,2),denominator)
        right = left+F(2,denominator)
        for a,b,i,j,u,v,side in orders:
            # First and second squared responses from the exact source.
            first = c[i]*u/(1+d[i]*u)
            last = c[j]*v/(1+d[i]*u+d[j]*v)
            worst = min(worst,abs(first-last)/(first+last))
            if (last>first)!=bool(side) or first==last:
                bad.add(path)
        result,bounds = range_check(left,right,orders,records,estimate)
        assert result==("open" if verdict=="split" else verdict)
        if verdict=="split":
            frontier.update((path+"0",path+"1"))
        else:
            if left<=d[0]<=right:
                true_seen = True
                assert path in bad or all(a<=t<=b for (a,b),t in zip(bounds,d))
            if verdict!="excluded":
                for pair,(a,b) in zip(hull,bounds,strict=True):
                    pair[0] = min(pair[0],a)
                    pair[1] = max(pair[1],b)
        counts[verdict] += 1
    assert frontier=={path for path,l,r in pending}
    complete = not frontier and not bad and not counts["open"] and true_seen
    print("cover",dict(counts),"frontier",len(frontier),"invalid",len(bad))
    print("worst relative squared signal",float(worst),"complete",complete)
    if complete:
        print("outer intervals",[[float(a),float(b)] for a,b in hull])
    return complete


def main():
    start = process_time()
    records,c,d,data = load()
    ledger,pending,n,distinct = build(records,c,d,start)
    raw = json.dumps([ledger,pending],default=str,separators=(',',':')).encode()
    print("sha256",sha256(raw).hexdigest())
    print("pool, intervals, distinct commands",n,len(ledger),distinct)
    print("by depth",sorted(Counter(len(path) for path,_,_ in ledger).items()))
    verified = check(ledger,pending,records,d,data['setup'])
    print("proof",verified,"process seconds",round(process_time()-start,3))
    assert process_time()-start<180


if __name__=='__main__':
    assert __debug__
    main()
