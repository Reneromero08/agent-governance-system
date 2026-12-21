"""Three tests of what one reversible step itself determines.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B intrinsic.py --verify
"""
from emergence import BASE, EPS, dag, periodic, rotation
import json
import sys
import numpy as np

assert __debug__


def near(x, y):
    np.testing.assert_allclose(x, y, atol=EPS, rtol=0)


def tidy(x):
    return round(abs(float(x)), 10)


def laws():
    for real, d in [(True,4), (False,4), (False,9)]:
        q = int(np.sqrt(d))
        rng = np.random.default_rng(47400+d)
        steps = [('identity', np.eye(d)), ('generic', rotation(rng,d,real)),
                 ('clock', periodic(d,real)[0]),
                 ('involution', np.diag([-1]*q+[1]*(d-q)))]
        for tag, step in steps:
            for seed in (47421,47422):
                r = rotation(np.random.default_rng(seed),d,real)
                yield tag, seed, r@step@dag(r)


def lag_geometry(u):
    d = len(u)
    eye = np.eye(d)
    near(dag(u)@u, eye)
    v = eye
    rows = []
    for lag in range(1,2*d+1):
        v = u@v
        if np.isrealobj(v):
            w = np.linalg.eigvalsh((v+v.T)/2)
            minimum = max(0.,w[0],-w[-1])**2
            maximum = np.max(abs(w))**2
        else:
            angles = np.sort(np.angle(np.linalg.eigvals(v)))
            gap = np.diff(np.r_[angles,angles[0]+2*np.pi]).max()
            width = 2*np.pi-gap
            minimum = max(0.,np.cos(width/2))**2
            maximum = 1.
        trace = abs(np.trace(v)/d)**2
        assert minimum-EPS <= trace <= maximum+EPS
        rows.append([tidy(x) for x in (minimum,trace,maximum)])
    return rows


def path(u):
    # Return a skew generator commuting with U whose exponential is U
    # (or U^2 if U reverses real orientation).
    d = len(u)
    real = np.isrealobj(u)
    power = 2 if real and np.linalg.det(u)<0 else 1
    if np.max(abs(u-dag(u))) < EPS:
        w,v = np.linalg.eigh((u+dag(u))/2)
    else:
        w,v = np.linalg.eig(u)
    near(dag(v)@v,np.eye(d))
    phases = np.angle(w)
    if not real:
        g = (v*(1j*phases))@dag(v)
    else:
        minus = np.flatnonzero(abs(w+1)<EPS)
        phases[minus] = 0
        a = (v*(1j*power*phases))@dag(v)
        near(a.imag,0)
        g = a.real
        if power==1:
            assert len(minus)%2==0
            for i,j in minus.reshape(-1,2):
                x,y = v[:,i].real, v[:,j].real
                g += np.pi*(np.outer(x,y)-np.outer(y,x))
    near(g+dag(g),0)
    near(g@u,u@g)
    angles,b = np.linalg.eigh(-1j*g)
    for s in np.linspace(0,1,17):
        r = (b*np.exp(1j*s*angles))@dag(b)
        if real:
            near(r.imag,0)
        near(r@u,u@r)
        near(dag(r)@r,np.eye(d))
    near(r,np.linalg.matrix_power(u,power))
    return power


def symmetry(u):
    info = dict(path_power=path(u))
    # Test the simple +/-1 sector. Other phases form its complement.
    basis = []
    for sign in [1,-1]:
        _, s, vh = np.linalg.svd(u-sign*np.eye(len(u)))
        if sum(s<EPS)!=1:
            return info
        basis.append(dag(vh)[:,-1])
    x,y = basis
    pair = np.column_stack([x+y,x-y])/np.sqrt(2)
    near(dag(pair)@pair,np.eye(2))
    near(u@pair,pair[:,::-1])
    info['swap'] = True
    if np.isrealobj(u):
        for a in [1,-1]:
            for b in [1,-1]:
                changed = np.column_stack([a*x+b*y,a*x-b*y])/np.sqrt(2)
                near(np.sort(abs(dag(pair)@changed)**2,axis=0),[[0,0],[1,1]])
        info['preserved_under_signs'] = True
    else:
        phase = np.eye(len(u))+(1j-1)*np.outer(y,y.conj())
        near(phase@u,u@phase)
        near(abs(dag(pair)@phase@pair)**2,.5)
        info['alternative_overlap'] = .5
    return info


def aligned_basis(reflection, vector):
    # First axis in each eigenspace points along the projected launch.
    # The other columns are arbitrary completions, never inferred roles.
    w,v = np.linalg.eigh(reflection)
    parts, lengths = [], []
    for sign in (-1,1):
        sub = v[:,abs(w-sign)<EPS]
        x = dag(sub)@vector
        lengths.append(np.linalg.norm(x))
        x = x/lengths[-1]
        _,_,vh = np.linalg.svd(x.conj()[None,:],full_matrices=True)
        parts.append(sub@np.column_stack([x,dag(vh)[:,1:]]))
    return np.column_stack(parts), np.array(lengths)


def coordinates(u):
    d = len(u)
    q = int(np.sqrt(d))
    eye = np.eye(q)
    # Both symbolic launches use the same blank and uniform input.
    launch = np.kron(eye[0],np.ones(q)/np.sqrt(q))
    w = np.sqrt((1+1/q)/2)*eye[0]+np.sqrt((1-1/q)/2)*eye[1]
    alone = np.kron(eye-2*np.outer(w,w),eye)
    copy = np.zeros((d,d))
    for b in range(q):
        v = eye[0] if not b else (eye[0]-eye[b])/np.sqrt(2)
        copy += np.kron(eye-2*np.outer(v,v),np.outer(eye[b],eye[b]))
    worlds = [alone,copy]
    _,physical = np.linalg.eigh((u+dag(u))/2)
    frames = []
    for step in worlds:
        frame, weights = aligned_basis(step,launch)
        near(weights**2,[(1+1/q)/2,(1-1/q)/2])
        f = physical@dag(frame)
        near(dag(f)@f,np.eye(d))
        near(u@f,f@step)
        frames.append(f)
    near(frames[0]@launch,frames[1]@launch)
    return frames, launch


def reductions(rho,q):
    x = rho.reshape((q,)*4)
    return np.einsum('abcb->ac',x), np.einsum('abad->bd',x)


def records(u):
    frames, launch = coordinates(u)
    d = len(u)
    q = int(np.sqrt(d))
    eye = np.eye(q)
    blank = np.eye(d)[:,:q]
    near(u@u,np.eye(d))
    answers = []
    histories = []
    preparations = []
    for role,f in enumerate(frames):
        branches = f@blank
        preparations.append(branches)
        pure = f@launch
        mixed = branches@dag(branches)/q
        track = []
        stats = []
        for t in range(3):
            track.append(pure)
            v = dag(f)@pure
            coh = np.outer(v,v.conj())
            sep = dag(f)@mixed@f
            a,b = reductions(coh,q)
            am,bm = reductions(sep,q)
            expected = int(role==1 and t==1)
            outputs = []
            for j,vec in enumerate((dag(f)@branches).T):
                aj,bj = reductions(np.outer(vec,vec.conj()),q)
                near(bj,np.outer(eye[j],eye[j]))
                near(np.trace(aj@aj),1)
                if expected or role==1 or t%2==0:
                    k = j if expected else 0
                    near(aj,np.outer(eye[k],eye[k]))
                outputs.append(aj)
            near(sum(outputs)/q,am)
            near(am,a)
            near(bm,eye/q)
            if expected:
                near(a,eye/q)
                near(b,bm)
                # Dephased product branches have the same local states.
                near(sep,np.diag(np.eye(q).ravel())/q)
                near(np.diag(coh),np.diag(sep))
            else:
                near(b,np.ones((q,q))/q)
            distance = max(abs(np.linalg.eigvalsh(x-y)).sum()/2
                           for x in outputs for y in outputs)
            near(distance,expected)
            purity = np.trace(a@a).real
            near(purity,1/q if expected else 1.)
            stats.append(dict(t=t, response=tidy(distance),
                              coherent_A_purity=tidy(purity),
                              dephased_A_purity=tidy(np.trace(am@am).real),
                              B_retained=q, global_overlap=tidy(np.trace(coh@sep).real)))
            branches, pure, mixed = u@branches,u@pure,u@mixed@dag(u)
        histories.append(np.stack(track))
        answers.append(stats)
    near(histories[0],histories[1])
    near(np.vdot(histories[0][0],histories[0][1]),-1/q)
    near(histories[0][0],histories[0][2])
    # The symbolic input alternatives need not agree in physical space.
    assert np.linalg.norm(abs(dag(preparations[0])@preparations[1])-eye)>EPS
    return dict(q=q, same_trajectory=True, same_labeled_branches=False,
                squared_overlap=tidy(1/q**2), isolated=answers[0], transfer=answers[1])


def main():
    rows = []
    for name,seed,u in laws():
        row = dict(law=name,seed=seed,D=len(u),field='real' if np.isrealobj(u) else 'complex',
                   lag=lag_geometry(u),symmetry=symmetry(u))
        phase = -1 if np.isrealobj(u) else np.exp(.37j)
        near(lag_geometry(phase*u),row['lag'])
        if name=='involution':
            row['records'] = records(u)
        if len(rows)%2:
            assert dict(rows[-1],seed=seed) == row
        rows.append(row)
        if 'records' in row:
            r = row['records']
            print(row['field'],len(u),seed,'matched',r['same_trajectory'],
                  'A response',[[s['response'] for s in r[k]] for k in ['isolated','transfer']])
    data = json.dumps(rows,indent=1)+'\n'
    path = BASE/'intrinsic.json'
    if sys.argv[1:]==['--verify']:
        assert path.read_text()==data
        print('Dynamics-only ledger reproduced')
    elif sys.argv[1:]==['--record']:
        with path.open('x') as out:
            out.write(data)
    else:
        raise SystemExit('Use --verify to replay')


if __name__=='__main__':
    main()
