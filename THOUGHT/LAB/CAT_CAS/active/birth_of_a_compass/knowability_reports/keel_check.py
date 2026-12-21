"""Check paid probes in a different basis and exhibit lost observations.

FRAME: readout
OFF-FRAME: choosing which remembered experimental permissions to challenge
CARRIER: catalytic_tape
REPRO: python3 -B audit_keel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transferring knowledge across silent changes of frame
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software instrument, no hardware claim
"""
from fractions import Fraction as Q
from random import Random
from quay_check import apply, dot, unit, Proof

CASES = ((1,0),(1,1),(2,1),(2,2),(3,3),(1,2))


def rank(rows):
    p = Proof()
    for v in rows:
        p.add(v+[0])
    return len(p.pivots)


def plus(g,a,b):
    return [[x+z*w for x,w in zip(row,b,strict=True)]
            for row,z in zip(g,a,strict=True)]


def dominance(g,m):
    p = [apply(g,mcol) for mcol in zip(*m)]
    return min(2*p[i][i]-sum(abs(v+p[j][i]) for j,v in enumerate(row) if j!=i)
               for i,row in enumerate(p))


def panel(j,g):
    n = len(g)
    for c,(r,pairs) in enumerate(CASES):
        rng = Random(440000+100*j+c)
        def vec(k=1):
            return [rng.randint(-k,k) for _ in range(n)]
        m = [vec() for _ in range(n)]
        for i in range(n):
            m[i][i] += 8*n
        target = vec(3)
        h = g
        for _ in range(pairs):
            h = plus(h,vec(),vec())
        yield c,r,h,m,target


def audit(g,h,m,target,r,row,arm):
    n = len(m)
    u,y,probes = [],[],[]
    for kind,v,*value in row['log']:
        if kind=='read':
            assert value==[sum(dot(v,apply(h,z)) for z in y)]
            probes[-1].append(v)
        elif kind=='lost':
            assert any(dot(v,apply(h,z)) for z in y)
            assert row['status']=='collision'
        else:
            assert kind=='launch' and value==[apply(m,v)]
            assert all(dot(v,apply(h,z))==0 for z in y)
            u.append(v)
            y.append(value[0])
            probes.append([])
    if row['status']!='solved':
        return
    assert len(u)==rank(u)==n and len(row['steps'])==n-1
    assert [list(map(Q,c)) for c in row['model']]==list(map(list,zip(*m)))
    assert apply(m,list(map(Q,row['command'])))==target
    if arm!='live' or not row['promised']:
        return
    # Future commands form a basis for the surviving subspace, independently
    # of the coordinates used by the learner. Recompute every innovation.
    seen = []
    for i,s in enumerate(row['steps']):
        space = u[i:]
        q = probes[i]
        assert len(seen)==s['prior']
        assert rank(space+q)==len(space) and rank(q)==len(q)==s['paid']
        def restrict(directions):
            return [[dot(v,z) for v in directions] for z in seen]
        assert rank(restrict(space))==s['visible']
        if s['route']=='span':
            assert len(seen)==r and rank(restrict(q))==len(q)==s['visible']
        elif s['route']=='cleared':
            assert rank(q+space[1:])==len(q)==len(space)-1
        else:
            assert s['route']=='resolve' and len(q)==len(space)
            z = [sum(t) for t in zip(*y[:i+1])]
            delta = [a-b for a,b in zip(apply(h,z),apply(g,z),strict=True)]
            seen.append(delta)
            if rank(restrict(space))==s['visible']:
                seen.pop()
        assert len(seen)==s['rank']<=r and rank(seen)==len(seen)


def inverse(rows):
    n = len(rows)
    a = [list(map(Q,v+e)) for v,e in zip(rows,unit(n),strict=True)]
    for i in range(n):
        j = next(j for j in range(i,n) if a[j][i])
        a[i],a[j] = a[j],a[i]
        a[i] = [x/a[i][i] for x in a[i]]
        for j in range(n):
            if j!=i:
                a[j] = [x-a[j][i]*y for x,y in zip(a[j],a[i],strict=True)]
    return [list(col) for col in zip(*(v[n:] for v in a))]


def omissions(g,m,log):
    # One perturbation per quiet reading. The lapse is invisible even
    # to *all* later cumulative measurements along the original commands.
    n = len(g)
    y = [e[2] for e in log if e[0]=='launch']
    u = [e[1] for e in log if e[0]=='launch']
    dual = inverse(y)
    margin = dominance(g,m)
    counts = []
    for i in range(n-1):
        q = []
        t = -1
        for event in log:
            if event[0]=='launch':
                t += 1
            elif t==i:
                assert event[2]==0
                q.append(event[1])
        assert len(q)==n-i-1
        b = [x-z for x,z in zip(dual[i],dual[i+1],strict=True)]
        assert apply(y,b)==[int(j==i)-int(j==i+1) for j in range(n)]
        for j,a in enumerate(inverse(q+u[:i+1])[:len(q)]):
            assert apply(q,a)==unit(len(q))[j]
            assert any(apply(u[i+1:],a))
            # Symmetric row deficit increases by at most this amount.
            bound = 2*n*max(map(abs,a))*max(map(abs,apply(list(zip(*m)),b)))
            scale = Q(margin,2)/(1+bound)
            assert dominance(plus(g,[scale*x for x in a],b),m)>0
        counts.append(len(q))
    return counts


def last_pair():
    # With one remaining scalar, a quiet-path universal strategy must
    # probe along the nominal last command. A nonzero reply breaks it.
    g = [[64,0],[0,64]]
    h,k = (plus(g,a,[1,0]) for a in ([0,1],[1,1]))
    assert dominance(h,unit(2))>0 and dominance(k,unit(2))>0
    forms = [apply(z,[1,0]) for z in (h,k)]
    assert [v[1] for v in forms]==[1,1] and rank(forms)==2
    return forms
