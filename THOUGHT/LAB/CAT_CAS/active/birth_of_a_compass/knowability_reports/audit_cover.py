"""Truth-side finite algebra, reversible meter and intervention census.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_cover.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inferring composite detectors while the reversible input is unknown
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one finite primitive, unknown reversible slot, stock lamps
"""
from collections import Counter
from hashlib import sha256
from itertools import permutations,product
import json
from pathlib import Path
from random import Random
from resource import getrusage,RUSAGE_SELF
import sys
from time import process_time,perf_counter
from cover import enter,text

HERE = Path(__file__).resolve().parent


class Device:
    def __init__(self,n,d,slot,table):
        self.n,self.d,self.slot,self.table = n,d,slot,table
        self.inv = {}
        for k,z in table.items():
            self.inv[k[:slot]+(z,)+k[slot+1:]] = k[slot]
        assert len(table)==len(self.inv)==n**d
        seen = {0,1}
        while True:
            more = {table[k] for k in product(seen,repeat=d)}-seen
            if not more:
                break
            seen.update(more)
        self.states = sorted(seen)

    def val(self,q,x=None):
        if isinstance(q,str):
            return x if q=='?' else 'ab'.index(q)
        return self.table[tuple(self.val(p,x) for p in q)]

    def mask(self,tests):
        return {x for x in self.states if all(self.val(p,x)=='ab'.index(c) for c,p in tests)}


class Meter:
    def __init__(self,w):
        self.w = w
        self.tape = {}
        self.active = ['a']
        self.ops = 0
        self.digest = sha256()

    def buy(self,c):
        assert c=='b' and self.active==['a']
        self.active.append(c)
        self.digest.update(b'@b')

    def read(self,c,q):
        assert c in self.active and (c,q) not in self.tape
        w = self.w
        buf,stack,undo = [],[],[]
        for k in reversed(q):
            if k!='+':
                stack.append(len(buf))
                buf.append('ab'.index(k))
            else:
                args = tuple(stack.pop() for _ in range(w.d))
                i = args[w.slot]
                buf[i] = w.table[tuple(buf[j] for j in args)]
                undo.append(args)
                stack.append(i)
        assert len(stack)==1
        bit = int(buf[stack[0]]=='ab'.index(c))
        for args in reversed(undo):
            buf[args[w.slot]] = w.inv[tuple(buf[j] for j in args)]
        assert buf==['ab'.index(k) for k in reversed(q) if k!='+']
        self.ops += 2*len(undo)
        self.tape[c,q] = bit
        self.digest.update((c+q+str(bit)).encode())
        return bit


def cases():
    for i,cols in enumerate(product(permutations(range(3)),repeat=3)):
        for j in range(2):
            tab = {k:cols[k[1-j]][k[j]] for k in product(range(3),repeat=2)}
            yield 'cold',str(i)+'-'+str(j),Device(3,2,j,tab)
    rng = Random(198451)
    for t in range(14):
        n = 7 if t==13 else 5
        for name,(d,j) in zip('KMQVX',[(2,0),(2,1),(3,0),(3,1),(3,2)]):
            table = {}
            for a in product(range(n),repeat=d-1):
                outputs = list(range(n))
                if 0<t<13:
                    rng.shuffle(outputs)
                for x in range(n):
                    k = a[:j]+(x,)+a[j:]
                    table[k] = outputs[x] if 0<t<13 else sum(k)%n
            yield 'stream',name,Device(n,d,j,table)
    for n,j in product((5,8,12),(0,1)):
        cols = [list(range(n)) for _ in range(n)]
        path = [0]+list(range(2,n))
        for t,(x,y) in enumerate(zip(path,path[1:])):
            col = cols[t%2]
            col[x],col[y] = col[y],col[x]
        tab = {k:cols[k[1-j]][k[j]] for k in product(range(n),repeat=2)}
        yield 'path',str(n)+'-'+str(j),Device(n,2,j,tab)


def grade(w,lab,r):
    rows = r['rows']
    assert len(lab.tape)==r['reads']<=25000 and lab.ops==r['ops']<=2000000
    assert lab.active==['a','b'] and all(q.count('+')<=128 for c,q in lab.tape)
    assert w.slot in r['slots']
    for j,a,b,c in r['eliminated']:
        assert lab.tape[c,a]==lab.tape[c,b]==1
        assert [i for i,(x,y) in enumerate(zip(a[1:],b[1:])) if x!=y]==[j]
    ids = [w.val(s['sample']) for s in rows]
    broken = []
    for i,s in enumerate(rows):
        seen = w.mask(s['probes'])
        if seen!={ids[i]}:
            broken.append((i,ids[i],sorted(seen)))
    ok = None
    if r['status']=='certified':
        # Reachable pairs under all finite ground terms.
        pairs = {(0,0),(1,1)}
        while True:
            fresh = {(r['table'][tuple(x for x,y in k)],w.table[tuple(y for x,y in k)])
                     for k in product(pairs,repeat=w.d)}-pairs
            if not fresh:
                break
            pairs |= fresh
        ok = (len(ids)==len(w.states)==len(pairs) and sorted(ids)==w.states
              and pairs==set(enumerate(ids)))
    return dict(status=r['status'],correct=ok,broken=broken,slots=r['slots'],
                eliminated=r['eliminated'],digest=lab.digest.hexdigest(),
                reads=len(lab.tape),ops=lab.ops,bill=len(lab.tape)+lab.ops+512,
                query_bytes=sum(1+len(q) for c,q in lab.tape),
                proposals=r['proposals'],abstracted=r['abstracted'],reused=r['reuse'])


def outer(p):
    if '?' in p:
        return '?'
    return tuple(outer(x) if isinstance(x,tuple) and '?' in text(x) else x for x in p)


def causal(w,r,name,rule=None):
    from gap_checks import depths
    # Normalize only in the grader. Both argument positions are permitted.
    cols = [[w.table[(x,y) if w.slot==0 else (y,x)] for x in w.states]
            for y in w.states]
    assert w.states==list(range(w.n))
    dist = depths(cols,w.states,{0,1})
    known,valid,blocked = {0,1},{0:0,1:0},{}
    chain = []
    for i,s in enumerate(r['rows'][2:],2):
        x = w.val(s['sample'])
        previous = known.copy()
        known.add(x)
        if len(s['probes'])!=1:
            continue
        c,p = s['probes'][0]
        parent = (c,outer(p))
        j = next((a for a,t in enumerate(r['rows'][:i]) if parent in t['probes']),None)
        if j not in valid or (j>=2 and s['at']<=r['rows'][j]['at']):
            continue
        k = valid[j]+1
        candidates = {v for v in w.states if v not in previous and dist.get((x,v))==k}
        if not candidates:
            continue
        if j>=2:
            mask = w.mask(r['rows'][j]['probes'])
            def deny(tests):
                return w.mask(tests) in (mask,set(w.states)-mask)
            lab = Meter(w)
            alt = enter(lab,name,w.d,{},deny=deny,rule=rule)
            checked = grade(w,lab,alt)
            assert not checked['broken']
            blocked[j] = [alt['status'],alt['reads'],alt['ops']]
            if alt['status']=='cap':
                continue
            for t in alt['rows']:
                m = w.mask(t['probes'])
                candidates = {v for v in candidates if (x in m)==(v in m)}
        if candidates:
            valid[i] = k
            chain.append((i,j,x,min(candidates),k))
    return dict(depth=max(valid.values()),ceiling=max(dist.values()),chain=chain,blocked=blocked)


def census():
    memory = {}
    for tick,(panel,name,w) in enumerate(cases()):
        arms = {}
        for a in ('live','erased','trusted','flat','first'):
            lab = Meter(w)
            mem = memory if a=='live' and panel=='stream' else {}
            r = enter(lab,name,w.d,mem,a,w.slot if a=='trusted' else None)
            receipt = grade(w,lab,r)
            if a!='first':
                assert receipt['correct'] is not False and not receipt['broken']
            if a=='live':
                receipt['before'] = r['before']
                receipt['rules'] = [(text(s['sample']),[(c,text(p)) for c,p in s['probes']],
                                     s['at']) for s in r['rows'][2:]]
                if panel=='path':
                    receipt.update(causal(w,r,name))
            arms[a] = receipt
        yield dict(tick=tick,panel=panel,device=name,n=w.n,slot=w.slot,arity=w.d,arms=arms)


def main(write):
    start,cpu = perf_counter(),process_time()
    path = HERE/'cover_stream.jsonl'
    previous = path.read_text().splitlines(keepends=True) if path.exists() else []
    tally = Counter()
    with path.open('a' if write else 'r') as out:
        for i,row in enumerate(census()):
            line = json.dumps(row,sort_keys=True,separators=(',',':'))+'\n'
            if i<len(previous):
                assert previous[i]==line
            else:
                assert write
                out.write(line)
                out.flush()
            for a,z in row['arms'].items():
                tally[row['panel'],a,'unsound' if z['broken'] or z['correct'] is False
                      else z['status']] += 1
    assert i+1==508 and len(previous)<=508
    print(tally)
    print('elapsed cpu peak KiB',perf_counter()-start,process_time()-cpu,
          getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
