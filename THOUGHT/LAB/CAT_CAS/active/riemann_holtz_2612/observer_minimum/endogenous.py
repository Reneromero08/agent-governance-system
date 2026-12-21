"""Natural alternatives on a single uninterrupted orbit.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B endogenous.py --verify
"""
from intrinsic import BASE, EPS, rotation, periodic, laws, coordinates, dag, near
from itertools import product, permutations
from collections import Counter
import json
import sys
import numpy as np

assert __debug__


def systems():
    for real,d in [(True,16),(False,16),(False,45)]:
        rng = np.random.default_rng(55100+d)
        for kind,step in [('identity',np.eye(d)),('generic',rotation(rng,d,real)),
                          ('clock',periodic(d,real)[0])]:
            for seed in [55121,55122]:
                v = rotation(np.random.default_rng(seed),d,real)
                yield kind,seed,v@step@dag(v)


def volume(x):
    return float(np.linalg.det(dag(x)@x).real)


def representatives(u):
    # Return alternative mathematical witnesses. No reference state or
    # operation other than a step is an input to this construction.
    d = len(u)
    val,vec = np.linalg.eig(u)
    near(dag(vec)@vec,np.eye(d))
    for phase in (0.,.713):
        if np.isrealobj(u):
            x = np.zeros(d)
            for z,v in zip(val,vec.T):
                if z.imag>EPS:
                    x += 2*(np.exp(1j*phase*z.imag)*v).real
                elif abs(z.imag)<EPS:
                    x += v.real
        else:
            x = vec@np.exp(1j*phase*val.imag)
        x /= np.sqrt(d)
        near(abs(dag(vec)@x)**2,1/d)
        history = [x]
        for _ in range(d):
            history.append(u@history[-1])
        near(history[-1],history[0])  # tested clocks have phase +1
        v = np.column_stack(history[:-1])
        near(dag(v)@v,np.eye(d))
        near(volume(v),1)
        near(volume(v[:,[0,0]]),0)
        yield v


def alternatives(u):
    d = len(u)
    near(dag(u)@u,np.eye(d))
    # A necessary and sufficient spectral test, independent of launch.
    z = np.linalg.eigvals(u)
    scores = [abs(np.mean(z**t)) for t in range(1,d)]
    passes = max(scores)<EPS
    info = dict(unit_volume_possible=bool(passes),
                first_nonzero_trace=next((i+1 for i,s in enumerate(scores) if s>=EPS),None))
    if not passes:
        return info,[]
    frames = list(representatives(u))
    assert abs(np.vdot(frames[0][:,0],frames[1][:,0])) < 1-EPS
    q, = [n for n in range(2,d) if n*n*(n+2)==d]
    step = d//q
    for v in frames:
        for origin in range(d):
            idx = (origin+step*np.arange(q))%d
            planes = [v[:,(idx+k)%d] for k in range(3)]
            near(u@planes[0],planes[1])
            near(u@planes[1],planes[2])
            near(volume(np.column_stack(planes)),1)
            near(dag(planes[0])@planes[1],0)
            # Coefficients in the ordered basis i<j for x wedge y.
            x,y = v[:,origin],v[:,(origin+1)%d]
            wedge = np.outer(x,y)-np.outer(y,x)
            near(wedge.T,-wedge)
            near(np.linalg.norm(np.triu(wedge,1))**2,1)
    info.update(q=q,representatives=2,origins_each=d,combined_rank=3*q,
                squared_volume=1,repeated_volume=0)
    return info,frames


def old_case(u):
    frames,x = coordinates(u)
    v = frames[0]@x
    near(frames[1]@x,v)
    h = np.column_stack([v,u@v,u@u@v])
    near(h[:,2],v)
    overlap = abs(np.vdot(v,u@v))**2
    near(overlap,1/len(u))
    near(volume(h[:,:2]),1-overlap)
    near(volume(h),0)
    assert np.linalg.matrix_rank(h,tol=EPS)==2
    return dict(squared_overlap=round(float(overlap),10),
                pair_volume_squared=round(float(1-overlap),10),rank=2,
                triple_volume_squared=0,orthogonal_pair=False)


def visits(q):
    d = q*q*(q+2)
    starts = [b*(d//q) for b in range(q)]
    contexts = np.full((q,q),-1,dtype=int)
    occupied = set()
    for b,t in enumerate(starts):
        contexts[b,b] = t+1
        occupied.update([t,t+1,t+2])
    for a,b in product(range(q),repeat=2):
        if a!=b:
            k = next(i for i in range(d-1) if not {i,i+1} & occupied)
            contexts[a,b] = k
            occupied.update([k,k+1])
    assert len(occupied)==q+2*q*q
    return starts,contexts


def partial(q,starts,contexts,g):
    # Coordinate witnesses label existing states. No step is modified.
    d = q*q*(q+2)
    labels = {t:(b,0) for b,t in enumerate(starts)}
    for a,b in product(range(q),repeat=2):
        t = int(contexts[a,b])
        labels[t] = (b,1+a)
        labels[t+1] = (g[a][b],1+q+a)
    left = sorted(set(product(range(q),range(d//q)))-set(labels.values()))
    empty = [i for i in range(d) if i not in labels]
    labels.update(zip(empty,left,strict=True))
    cells = np.array([labels[i] for i in range(d)])
    assert len(set(labels.values()))==d
    for b,t in enumerate(starts):
        assert cells[t:t+3].tolist()==[[b,0],[b,b+1],[0,1+q+b]]
    for b in range(q):
        assert len({g[a][b] for a in range(q)})>=2
    return cells


def context_catalog(q):
    starts,ctx = visits(q)
    choices = [[p for p in permutations(range(q)) if p[a]==0] for a in range(q)]
    result = []
    for g in product(*choices):
        br = partial(q,starts,ctx,g)
        result.append((g,br))
    return starts,ctx,result


def completions(q,br):
    allocated = [(0,0)]+[(a,1) for a in range(q)]
    grid = set(product(range(q),range(q+2)))
    for f in product(range(q+2),repeat=q):
        used = allocated+list(enumerate(f))
        if len(set(used))!=len(used):
            continue
        ac = np.array(used+sorted(grid-set(used)))
        yield f,np.column_stack([br[:,0],ac[br[:,1]]])


def inverse(table,q):
    idx = np.full((q,q,q+2),-1,int)
    idx[tuple(table.T)] = np.arange(len(table))
    assert np.min(idx)>=0
    return idx


def controls(q,idx,starts):
    # Conditional diagnostic on sums and mixtures of existing visits only.
    # Coordinate order B,A,C. The diagonal probabilities agree by construction.
    purities = []
    for k in [1,2]:
        loc = np.array(starts)+k
        pure = np.isin(idx,loc).astype(float)/np.sqrt(q)
        mixed = np.isin(idx,loc).astype(float)/q
        near(pure**2,mixed)
        row = []
        for axis in range(3):
            vec = np.moveaxis(pure,axis,0).reshape(pure.shape[axis],-1)
            marg = vec@vec.T
            sep = np.diag(np.moveaxis(mixed,axis,0).reshape(len(vec),-1).sum(axis=1))
            near(np.diag(marg),np.diag(sep))
            if k==1 or axis!=1:
                near(marg,sep)
            row.append(round(float(np.trace(marg@marg)),10))
        purities.append(row)
    return purities


def audit_family(q):
    starts,ctx,tests = context_catalog(q)
    tally = Counter()
    witnesses = {}
    all_g = []
    for g,br in tests:
        first = None
        counts = Counter()
        for f,table in completions(q,br):
            idx = inverse(table,q)
            if first is None:
                first = table,idx
            # All A and B symbol projectors agree on the complete orbit.
            # Check every B matrix unit by its ordered address pairs, too.
            assert np.array_equal(table[:,:2],first[0][:,:2])
            for b in range(q):
                assert sorted(zip(idx[0].flat,idx[b].flat))==sorted(
                    zip(first[1][0].flat,first[1][b].flat))
            for a,b in product(range(q),repeat=2):
                t = ctx[a,b]
                assert table[t].tolist()==[b,a,1]
                assert table[t+1].tolist()==[g[a][b],a,f[a]]
            for b,t in enumerate(starts):
                assert table[t:t+3].tolist()==[[b,0,0],[b,b,1],[0,b,f[b]]]
            n = len(set(f))
            counts[n]+=1
            tally[n]+=1
            purity = controls(q,idx,starts)
            expected = sum(v*v for v in Counter(f).values())/q**2
            near(purity[0],[1/q,1/q,1])
            near(purity[1],[1,expected,expected])
            if n not in witnesses:
                witnesses[n] = dict(f=list(f),table=table.tolist(),purity_BAC=purity)
        all_g.append(dict(g=[list(p) for p in g],counts=dict(counts)))
    return dict(starts=starts,comparison_ticks=ctx.tolist(),rules=all_g,
                counts=dict(tally),examples=witnesses)


def main():
    prior = []
    for kind,seed,u in laws():
        if kind=='involution':
            prior.append(dict(D=len(u),field='real' if np.isrealobj(u) else 'complex',
                              seed=seed,**old_case(u)))
    cases = []
    families = {}
    for tag,seed,u in systems():
        info,frames = alternatives(u)
        if frames:
            q = info['q']
            if q not in families:
                families[q] = audit_family(q)
            # Conjugating to orbit addresses leaves one identical cyclic
            # shift for every origin. Each table merely renames its rows.
            for v in frames:
                near(dag(v)@u@v,np.roll(np.eye(len(u)),1,axis=0))
                for example in families[q]['examples'].values():
                    table = np.array(example['table'])
                    h = inverse(table,q).ravel()
                    w = v[:,h]
                    near(dag(w)@w,np.eye(len(u)))
                    near(u@w,v[:,(h+1)%len(u)])
                    for offset in range(3):
                        slots = np.array(families[q]['starts'])+offset
                        near(volume(dag(w)@v[:,slots]),1)
        row = dict(law=tag,seed=seed,field='real' if np.isrealobj(u) else 'complex',
                   D=len(u),**info)
        if len(cases)%2:
            assert dict(cases[-1],seed=seed)==row
        cases.append(row)
    for q,record in families.items():
        print('q',q,'visits',record['starts'],'contexts',record['comparison_ticks'],
              'rules',len(record['rules']),'distinct C outcomes',record['counts'])
    data = json.dumps(dict(prior=prior,cases=cases,families=families),indent=1)+'\n'
    path = BASE/'endogenous.json'
    if sys.argv[1:]==['--verify']:
        assert path.read_text()==data
        print('Endogenous ledger reproduced')
    elif sys.argv[1:]==['--record']:
        with path.open('x') as out:
            out.write(data)
    else:
        raise SystemExit('Use --verify to replay')


if __name__=='__main__':
    main()
