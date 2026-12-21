"""Check exact reachable representations, shorter-observation obstructions and deletion.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_echo.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-generated tests and representation growth from complex returns
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear software experiments with exact complex observations
"""
from functools import lru_cache
from pathlib import Path
import json
from resource import getrusage,RUSAGE_SELF
import sys
from time import perf_counter,process_time
from sympy import QQ_I

from echo import learn,coordinates
from echo_plant import panels,violation,Meter

HERE = Path(__file__).resolve().parent
Z,O = QQ_I.zero,QQ_I.one


def inner(x,y):
    return sum((QQ_I(a.x,-a.y)*b for a,b in zip(x,y,strict=True) if a and b),Z)


def mix(columns,c):
    return tuple(sum((v*b for v,b in zip(row,c,strict=True) if v and b),Z)
                 for row in zip(*columns))


def span(vs):
    basis = {}
    for v in vs:
        x = v
        for i,r in basis.items():
            if x[i]:
                x = tuple(a-x[i]*b for a,b in zip(x,r))
        k = next((i for i,b in enumerate(x) if b),None)
        if k is not None:
            basis[k] = tuple(a/x[k] for a in x)
    return len(basis)


def charge(m,r):
    assert m.seen==set(r['cache']) and m.cost==r['stats']['ops']
    return dict(status=r['status'],rank=len(r['prep']),reads=len(m.seen),
                letters=sum(map(len,m.seen)),digest=m.digest.hexdigest(),**r['stats'])


def validate(w,r):
    assert r['status']=='certified' and w.sigma in r['after']
    P = [w.vector(p) for p in r['prep']]
    Q = [w.vector(q,True) for q in r['tests']]
    n = len(P)
    assert span(P)==span(Q)==n and P[0]==Q[0]==w.vector('')
    for j,p in enumerate(r['prep']):
        for a in '0123':
            assert w.vector(p+a)==mix(P,r['edges'][j,a])
        image = [inner(t,P[j]) for t in Q]
        assert mix(tuple(zip(*r['inverse'])),image)==tuple(O if i==j else Z for i in range(n))
    # The physical initial state, output functional and all action images
    # intertwine. Induction therefore checks every finite continuation.
    unknown = w.mixture()
    m = Meter(w,unknown)
    c = coordinates(r,m.read)
    assert mix(P,c)==tuple(QQ_I(*v) for v in unknown)
    return dict(reads=len(m.seen),ops=m.cost,digest=m.digest.hexdigest())


def verify_chain(w,r,device,prior):
    @lru_cache(None)
    def dual(q):
        return w.vector(q,True)
    @lru_cache(None)
    def normalized(q):
        v = dual(q)
        k = next((x for x in v if x),None)
        return tuple(x/k for x in v) if k else ()
    levels = [[w.vector('')]]
    P = [w.vector(p) for p in r['prep']]
    accepted = {0:0}
    ablations,events = {},[]
    for i,step in enumerate(r['log'],1):
        p,q,j = step['p'],step['q'],step['parent']
        k = len(p)
        assert p[:-1]==r['prep'][j] and i>j and len(q)==k
        part = mix(P[:i],step['c'])
        residual = tuple(x-y for x,y in zip(P[i],part))
        diff = inner(dual(q),residual)
        assert diff and diff==step['actual']-step['predicted']
        assert all(not inner(dual(t),residual) for t in r['tests'][:i])
        # Exhaust the span of all shorter detector vectors independently
        # by extending a basis in the physical space with the true adjoints.
        while len(levels)<k:
            prev = levels[-1]
            nxt = prev.copy()
            for t in prev:
                for a in '0123':
                    u = tuple(sum((QQ_I(b,c)*t[h] for h,b,c in row),Z)
                              for row in w.reverse[a])
                    if span(nxt+[u])>len(nxt):
                        nxt.append(u)
            levels.append(nxt)
        assert all(not inner(t,residual) for t in levels[k-1])
        necessary = True
        if j:
            if j not in ablations:
                forbidden = normalized(r['tests'][j])
                meter = Meter(w)
                alt = learn(meter.read,device,prior.copy(),deny=lambda s:normalized(s)==forbidden)
                assert all(normalized(s)!=forbidden for s in alt['tests'])
                ablations[j] = dict(**charge(meter,alt),tests=alt['tests'])
            alt = ablations[j]
            necessary = alt['status'] not in ('cap','contradiction') and all(
                not inner(dual(t),residual) for t in alt['tests'])
        if necessary and accepted.get(j)==k-1:
            accepted[i] = k
        events.append(dict(p=p,q=q,parent=j,k=k,strict=i in accepted,
                           predicted=str(step['predicted']),measured=str(step['actual']),
                           residual=str(diff),reads=step['reads'],ops=step['ops'],
                           coordinates=list(map(str,step['c']))))
    return dict(events=events,ablations=ablations,strict=max(accepted.values()))


def census():
    memory = {}
    for tick,(name,t,w) in enumerate(panels()):
        prior = memory.copy()
        arms = {}
        for arm in ('live','erased','oracle','broad','two','fixed'):
            meter = Meter(w)
            r = learn(meter.read,name,memory if arm=='live' else {},
                      arm,oracle=w.sigma if arm=='oracle' else None)
            z = charge(meter,r)
            if r['status']=='certified':
                z['calibration'] = validate(w,r)
            else:
                assert arm in ('fixed','two') or r['status']=='cap'
            if arm=='live':
                z.update(start=r['start'],after=r['after'],eliminated=r['eliminated'],
                         prep=r['prep'],tests=r['tests'])
                if r['status']=='certified':
                    z.update(verify_chain(w,r,name,prior))
            arms[arm] = z
        yield dict(tick=tick,device=name,round=t,dimension=w.n,arms=arms)


def controls():
    ring,zero = violation()
    m1,m2 = Meter(ring),Meter(zero)
    a,b = [learn(m.read,'hidden',{}) for m in (m1,m2)]
    assert a['cache']==b['cache'] and a['status']==b['status']=='certified'
    assert ring.vector('0'*7)!=zero.vector('0'*7) and ring.vector('0'*7)[0]!=zero.vector('0'*7)[0]
    assert all(ring.vector(q)[0]==zero.vector(q)[0] for q in a['cache'])
    # The scalar alphabet and its conjugate have the same absolute
    # response on every word. One complex reading distinguishes them.
    z = QQ_I(0,1)
    assert z!= -z and inner([z],[z])==inner([-z],[-z])==O
    return dict(identical=charge(m1,a),blind_word='0'*7,ring=1,zero=0,
                phase=[str(z),str(-z)])


def main(write):
    start,cpu = perf_counter(),process_time()
    path = HERE/'echo_stream.jsonl'
    prior = path.read_text().splitlines(keepends=True) if path.exists() else []
    with path.open('a' if write else 'r') as f:
        for i,row in enumerate(census()):
            line = json.dumps(row,sort_keys=True,separators=(',',':'))+'\n'
            if i<len(prior):
                assert line==prior[i]
            else:
                assert write
                f.write(line)
                f.flush()
        assert i==35 and len(prior)<=36
    print(controls())
    print('elapsed cpu peak KiB',perf_counter()-start,process_time()-cpu,
          getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
