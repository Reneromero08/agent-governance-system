"""Replay integer trajectories and check the midpoint criterion without importing the learner.

FRAME: readout
OFF-FRAME: certify a proposed return by forwarding it through the original source
CARRIER: catalytic_tape
REPRO: bash audit_backcast.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a failed test into labeled experience and a transferable repair experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software, forward service, local trace access, no hardware or space claim
"""
from collections import Counter
import base64
from hashlib import sha256
import json
import zlib
import numpy as np
import torch

from audit_afterimage import HOME,author,run,digest,HoloDriveV5
from formalgen.lean_certifier import certify_lean_source

ARCHIVE = HOME/'backcast.holo'


def read(key):
    return json.loads((HOME/('backcast_'+key+'.json')).read_text())


def load(row,side):
    disk,_ = HoloDriveV5.mount(ARCHIVE,master_nonce=b'compass-093-demo',
        generation=row['bank'][side],full_audit=True)
    try:
        state = disk.load_state_dict_numpy('block'+str(row['seed']),verify=True,zero_copy=False)
        model = author(row)
        # Stored FP32 payloads are compared in the native loaded dtype.
        for key,raw in state.items():
            loaded = torch.from_numpy(raw.copy()).to(model.state_dict()[key].dtype)
            assert digest(loaded.numpy())==row['bank']['source' if side=='prior' else 'recipient'][key]
        # The deployed parameters and the native deterministic buffers form C.
        tensors = model.state_dict() if side=='prior' else dict(model.named_parameters())
        for k,v in tensors.items():
            v.copy_(torch.from_numpy(state[k].copy()))
        return model
    finally:
        disk.close()


def parts(m,h):
    return [a.numpy() for u in h for a in m.shear_blocks(u)]


def step(w,i,mat):
    d = w.shape[1]//2
    src = w[:,d:] if i%2 else w[:,:d]
    change = np.rint(np.einsum('bi,bij->bj',src,mat)).astype('<i8')
    z = np.zeros_like(w)
    z[:,slice(0,d) if i%2 else slice(d,None)] = change
    return z


def path(mats,w,other=None):
    states,defects = [],[]
    for i,m in enumerate(mats):
        delta = step(w,i,m)
        if other is not None:
            defects.append(delta-step(w,i,other[i]))
        w = w+delta
        states.append(w)
    return np.stack(states,axis=1),np.stack(defects,axis=1) if defects else None


def verify(row):
    n,d = row['n'],row['width']
    rng = np.random.default_rng(row['seed'])
    h = tuple(torch.from_numpy(rng.standard_normal((n,row['steps'],3))*3).unbind(1))
    w = rng.integers(-524288,524289,(n,2*d))
    a,c = load(row,'prior'),load(row,'deployed')
    assert all(torch.equal(x.float().double(),y) for x,y in zip(a.parameters(),c.parameters(),strict=True))
    x = run(a,h,w,False)
    assert digest(w)==row['origin'] and digest(x)==row['endpoint']
    assert np.array_equal(run(a,h,x,True),w)
    bad = w.copy()
    bad[:,0] += 1
    assert (run(a,h,bad,False)!=x).any(1).all()
    z = run(c,h,x,True)
    miss = np.flatnonzero((w!=z).any(1))
    assert miss.tolist()==row['misses']
    y = run(a,h,z,False)
    replies = {}
    for name,call in row['calls'].items():
        ids = np.arange(n) if name=='first_call' else miss
        raw = zlib.decompress(base64.b64decode(call['proposal'],validate=True))
        q = np.frombuffer(raw,dtype='<i8').reshape(len(ids),2*d)
        v = run(a,tuple(u[ids] for u in h),q,False)
        assert digest(v)==call['reply']
        wins = (v==x[ids]).all(1)
        assert np.array_equal(wins,(q==w[ids]).all(1))
        assert ids[wins].tolist()==call['recovered']
        if name=='first_call':
            assert np.array_equal(q,z)
        else:
            if name=='learned':
                proposed,response = q,v
            for k in call['arms']:
                assert k not in replies and int(wins.sum())==row['repairs'][k]
                replies[k] = wins
    assert set(replies)==set(row['repairs'])
    h = tuple(u[miss] for u in h)
    w,z,x,y = (s[miss] for s in (w,z,x,y))
    p = run(c,h,y,True)
    ma,mc = parts(a,h),parts(c,h)
    truth,df = path(ma,w,mc)
    first,dg = path(ma,z,mc)
    assert np.array_equal(truth[:,-1],x) and np.array_equal(first[:,-1],y)
    # C prefixes of the true input, first and next proposal. The middle
    # trajectory must lie exactly halfway between the outer two at a cut.
    r,P,Q = [path(mc,v)[0] for v in (w,z,p)]
    assert np.array_equal(P[:,-1],x) and np.array_equal(Q[:,-1],y)
    hits = (r+Q==2*P).all(2)
    possible = hits.any(1)
    assert miss[possible].tolist()==row['possible']
    for name,cut in row['cuts'].items():
        if name in ('linear','rotate'):
            continue
        assert np.array_equal(hits[np.arange(len(miss)),cut],replies[name])
    if row['role']=='transfer':
        assert np.array_equal(hits[:,-1],replies['end'])
        # No new questions. Undo the local suffix on the saved second reply.
        ix = np.arange(len(miss)),row['cuts']['learned']
        cr = path(mc,proposed)[0][ix]
        br = path(mc,run(c,h,response,True))[0][ix]
        assert np.array_equal(cr,2*P[ix]-Q[ix])
        gap_z,gap_r = Q[ix]-P[ix],br-cr
        assert np.array_equal(br-P[ix],gap_r-gap_z)
        assert np.array_equal((gap_r==gap_z).all(1),replies['learned'])
        assert np.array_equal((P-r==Q-P).all(2),hits)
    else:
        assert not replies['learned'].any()
    left = (df!=0).any(2).sum(1)
    right = (dg!=0).any(2).sum(1)
    agreed = (df==dg).all((1,2))&(left==1)
    assert possible[agreed].all()
    if row['seed']==187093:
        i = np.flatnonzero((left==1)&~possible)[0]
        print('Single defect witness',row['seed'],int(miss[i]),'chosen cut',ix[1][i])
        for title,trace in [('truth',df),('proposal',dg)]:
            print(title,[(int(j),int(k),int(trace[i,j,k])) for j,k in zip(*np.nonzero(trace[i]))])
        print('Observed gaps',gap_z[i].tolist(),gap_r[i].tolist())
    return Counter(missed=len(miss),possible=int(possible.sum()),
        paired_single=int(agreed.sum()),single_truth=int((left==1).sum()),
        single_truth_impossible=int(((left==1)&~possible).sum()),
        multi_truth_impossible=int(((left>1)&~possible).sum()),
        both_one=int(((left==1)&(right==1)).sum()),
        learned_only=int((replies['learned']&~replies['signed']).sum()),
        signed_only=int((~replies['learned']&replies['signed']).sum()),
        admitted=sum(len(r['recovered']) for r in row['calls'].values()),
        tested=n+(len(row['calls'])-1)*len(miss))


@torch.no_grad()
def main():
    assert __debug__
    cert = certify_lean_source((HOME/'BackcastMidpoint.lean').read_text())
    assert cert.passed and cert.status=='lean_kernel_verified',cert.compiler_output
    print('Midpoint and stability identities',cert.certificate_sha256)
    d = read('records')
    assert d['archive']==sha256(ARCHIVE.read_bytes()).hexdigest()
    assert d['choice']==sha256((HOME/'backcast_choice.json').read_bytes()).hexdigest()
    assert [r['seed'] for r in d['rows']]==list(range(181093,191093,1000))
    by = {}
    for r in d['rows']:
        by.setdefault(r['family'],Counter()).update(verify(r))
    for k,v in by.items():
        print(k,dict(v))
    gate = read('gate')
    for key,panel in d['panels'].items():
        family = key.split('-')[0]
        rows = [r for r in d['rows'] if r['family'] in ('ordinary',family)]
        for k in panel['net']:
            assert panel['net'][k]==sum(r['repairs'][k] for r in rows)
            assert panel['held'][k]==sum(r['repairs'][k] for r in rows[2:])
        assert gate['rows'][key]['candidate']['value']==panel['net']['learned']
        assert gate['rows'][key]['baseline']['value']==max(v for k,v in panel['net'].items()
            if k not in ('learned','rollback'))
        assert panel['hindsight']==by[family]['possible']
    print('All original tapes, proposals, replies, midpoint tests and gate counts agree.')


if __name__=='__main__':
    main()
