"""Independent integer replay with no access to the new training or allocation functions.

FRAME: readout
OFF-FRAME: reallocate paid returns after a reversible sender update
CARRIER: catalytic_tape
REPRO: bash audit_rebid.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use a reply archive to invent and transfer a choice of experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline development and fresh native CPU weight corrections, no installed changes
"""
from hashlib import sha256
import json
import sys

import numpy as np
import torch
import audit_weft as parent
from audit_afterimage import HOME,author,run,digest,HoloDriveV5
from audit_backcast import parts,step

FILE = HOME/'rebid.holo'
NONCE = b'compass-097-demo'


def read(k):
    return json.loads((HOME/('rebid_'+k+'.json')).read_text())


def decode(disk,key,receipt,seed):
    raw = disk.get_slot('recoup',key)
    assert sha256(raw).hexdigest()==receipt['wire']
    loan = np.random.default_rng([4701,len(raw)]).integers(0,256,len(raw),dtype=np.uint8)
    assert digest(loan)==receipt['loan']['pre_hash']==receipt['loan']['post_hash']
    frame = np.linalg.qr(np.random.default_rng(seed).normal(size=(32,32)))[0]
    v = np.frombuffer(raw,dtype='<f8').reshape(-1,32)@frame.T
    assert np.max(abs(v-np.rint(v)))<.01
    return np.rint(v.ravel()).astype('<i8')


def programs(disk):
    rec = read('program')
    for k,d in rec['prior'].items():
        assert sha256((HOME/k).read_bytes()).hexdigest()==d
    for name,receipt in rec['transport'].items():
        packet = decode(disk,'program'+name,receipt,receipt['key']).astype('<u4').tobytes()
        assert len(packet)==512 and sha256(packet).hexdigest()==receipt['body']
        history = disk.get_slot('recoup','lineage'+('expand' if name=='linear' else name))
        assert len(history)==5*512
        assert packet==(history[:512] if name=='linear' else history[-512:])
        for level in range(5):
            program = history[512*level:512*(level+1)]
            assert program[0]==level
            for j in range(level):
                i,k = program[1+2*j:3+2*j]
                assert i<=k<14+j
                assert [i,k]==rec['history']['expand' if name=='linear' else name][j]['pair']
            size = 14+level
            end = 1+2*level+(3*size+1)*8
            v = np.frombuffer(program[1+2*level:end],dtype='<f8')
            assert np.isfinite(v).all() and (v[size:2*size]>=.001).all() and not any(program[end:])
    for row,pair in zip(parent.read('records')['rows'],rec['pairs'],strict=True):
        a,c = parent.source(row,'prior'),parent.source(row,'deployed')
        h,w = sample(row)
        x = run(a,h,w,False)
        ids = np.setdiff1d(np.arange(512,2560),row['selected']['canonical'])
        u = tuple(v[ids] for v in h)
        q = run(c,u,x[ids],True)
        y = run(a,u,q,False)
        call = row['waves'][2]['calls']['canonical']
        assert digest(q)==call['q'] and digest(y)==call['reply'] and digest(ids)==call['ids']
        assert np.array_equal(run(a,u,y,True),q)
        # The canonical decoder's virtual failure mask is exactly the real one.
        assert np.array_equal((run(c,u,y,True)==q).all(1),(x[ids]==y).all(1))
        assert pair['seed']==row['seed'] and pair['past_failures']==int((y[-1024:]!=x[-1024:]).any(1).sum())
    print('Development receipts and program ancestry verified',flush=True)


def sample(r):
    rng = np.random.default_rng(r['seed'])
    u = tuple(torch.from_numpy(rng.standard_normal((r['n'],r['steps'],3))*3).unbind(1))
    w = rng.integers(-r['limit'],r['limit']+1,(r['n'],2*r['width']))
    return u,w


def model(r,role):
    disk,_ = HoloDriveV5.mount(FILE,master_nonce=NONCE,generation=r['bank'][role],full_audit=True)
    try:
        m = author(r)
        data = disk.load_state_dict_numpy('block'+str(r['seed']),verify=True,zero_copy=False)
        for k,p in m.state_dict().items():
            t = torch.from_numpy(data[k].copy()).to(p.dtype)
            ref = r['bank']['source' if role=='prior' else 'recipient']
            assert digest(t.numpy())==ref[k]
            if role=='prior' or k in dict(m.named_parameters()):
                p.copy_(t)
        return m
    finally:
        disk.close()


def reflect(m,u,x,y):
    # Independent integer reconstruction of 093's signed boundary intervention.
    ops = parts(m,u)
    n,d = len(x),x.shape[1]//2
    p,q = x.copy(),y.copy()
    choices,scales,matching,point = [],[],[],[]
    for j in reversed(range(len(ops))):
        delta = q-p
        src,dst = (slice(d,None),slice(None,d)) if j%2 else (slice(None,d),slice(d,None))
        diff = delta[:,dst]
        z = np.einsum('bi,bij->bj',p[:,src],ops[j])
        frac = z-np.rint(z)
        scale = np.linalg.norm(p[:,src],axis=1)[:,None]/65536*np.linalg.norm(ops[j],axis=1)
        value = (.5-np.abs(frac))/np.maximum(1e-12,scale)
        scales.append(np.where(diff!=0,value,np.inf).min(1))
        matching.append((delta[:,src]==0).all(1)&(diff!=0).any(1))
        point.append((np.abs(diff).sum(1)==1)&((diff*frac)>0).any(1))
        choices.append(2*p-q)
        p -= step(p,j,ops[j])
        q -= step(q,j,ops[j])
    valid = np.stack(matching[::-1],axis=1)
    tight = valid&np.stack(point[::-1],axis=1)
    valid = np.where(tight.any(1)[:,None],tight,valid)
    scores = np.where(valid,np.stack(scales[::-1],axis=1),np.inf)
    j0 = np.where(valid.any(1),scores.argmin(1),len(ops)-1)
    out = np.stack(choices[::-1],1)[np.arange(n),j0]
    for j in reversed(range(len(ops))):
        out -= step(out,j,ops[j])*(j0>=j)[:,None]
    return out

def verify(r,disk,arms):
    a,c = model(r,'prior'),model(r,'deployed')
    h,w = sample(r)
    x = run(a,h,w,False)
    assert digest(w)==r['origin'] and digest(x)==r['endpoint']
    assert np.array_equal(run(a,h,x,True),w)
    bad = w.copy()
    bad[:,0] += 1
    assert (run(a,h,bad,False)!=x).any(1).all()
    radius,_ = parent.fields(c,a)
    assert np.array_equal(parent.flatten(a).astype('f4'),parent.flatten(c))
    models = [c]
    for k,receipt in enumerate(r['frames'],1):
        code = decode(disk,f"edit{r['seed']}_{k}",receipt,r['seed']+10*k+1)
        assert np.max(abs(code))<=32767 and not code[len(radius):].any()
        m = parent.change(c,code[:len(radius)],radius)
        info = r['updates'][k-1]
        assert info['accepted']==(info['trial']>info['before'])
        if not info['accepted']:
            assert np.array_equal(parent.flatten(m),parent.flatten(models[-1]))
        models.append(m)
    assert len(models)==3
    n = len(w)
    estimates = [run(m,h,x,True) for m in models]
    qmat = np.linalg.qr(np.random.default_rng(r['seed']).normal(size=(32,32)))[0]
    signed = estimates[2].copy()
    role = np.full(n,-1)
    receipt = r['calls']
    wins,indices = {},{}
    prior = np.zeros_like(w)
    for wave,names in enumerate((['start'],['second'],arms)):
        raw = disk.get_slot('recoup',f"wave{r['seed']}_{wave}")
        assert sha256(raw).hexdigest()==r['seals'][wave]
        seal = json.loads(raw)
        assert set(seal)==set(names)
        for arm in names:
            row = receipt[arm]
            ids = np.array(row['ids'])
            indices[arm] = set(ids)
            assert len(ids)==len(set(ids))==(512,256,n-768)[wave]
            assert ids.min()>=0 and ids.max()<n
            assert seal[arm]['ids']==ids.tolist()
            if wave<2:
                assert (np.array_equal(ids,np.arange(512)) if wave==0 else np.isin(ids,np.arange(512,1536)).all())
                role[ids] = wave
                q = estimates[wave][ids]
                prior[ids] = q
            else:
                q = (signed if arm=='signed' else estimates[1] if arm=='rollback' else estimates[2])[ids]
                assert not indices[arm]&(wins['start']|wins['second'])
                retry = role[ids]>=0
                if arm!='rollback':
                    assert (q[retry]!=prior[ids[retry]]).any(1).all()
            packed = np.zeros((len(q),32))
            packed[:,:q.shape[1]] = q
            assert digest(packed@qmat)==row['wire']
            assert digest(q)==row['proposal']==seal[arm]['proposal']
            y = run(a,tuple(u[ids] for u in h),q,False)
            assert digest(y)==row['reply']
            ok = (y==x[ids]).all(1)
            assert np.array_equal(ok,(q==w[ids]).all(1))
            assert ids[ok].tolist()==row['wins']
            wins[arm] = set(ids[ok])
            if wave<2:
                misses = ids[~ok]
                if len(misses):
                    signed[misses] = reflect(models[wave],tuple(u[misses] for u in h),x[misses],y[~ok])
    fresh = set(np.flatnonzero(role<0))
    early = set(range(n))-fresh
    solved = wins['start']|wins['second']
    assert indices['unopened']==fresh
    assert indices['rollback']==indices['expand']
    assert len(indices['expand']&early)==len(indices['rotate']&early)
    score = r['score']
    for k in arms:
        assert len(wins[k]|solved)==score['totals'][k]
        assert len(indices[k]&early)==score['retries'][k]
        assert len(wins[k]&early)==score['recovered'][k]
        assert len(wins['unopened']-indices[k])==score['displaced'][k]
        if k!='rollback':
            assert len(wins[k])-len(wins['unopened'])==len(wins[k]&early)-len(wins['unopened']-indices[k])
    both = all(d['accepted'] for d in r['updates'])
    for tag,left,right in [('dependent','expand','linear'),('reverse','linear','expand')]:
        extra = early&wins[left]-wins[right]-wins['success']
        assert sorted(extra if both else [])==score[tag]
    # Upper bound with exactly the available second-model proposals, using
    # the two observed schedules only for the comparisons above.
    changed = (role>=0)&(prior!=estimates[2]).any(1)
    eligible = changed.copy()
    eligible[list(solved)] = False
    assert int(eligible.sum())==r['diagnostics']['eligible']
    correct = (estimates[2]==w).all(1)
    available = eligible&correct
    assert np.array_equal(available,changed&correct)
    assert set(np.flatnonzero(available))==wins['oldest']&early
    headroom = min(int(available.sum()),len(fresh-wins['unopened']))
    # Preserve the recorded prefilter field, which includes changes on solved rows.
    out = dict(seed=r['seed'],budget=len(fresh),eligible=int(changed.sum()),
               recoverable=int(available.sum()),ceiling_over_new=headroom,
               gain=len(wins['expand'])-len(wins['unopened']),
               paid_early=len(solved),both=both)
    if score['dependent']:
        i = score['dependent'][0]
        out['example'] = dict(i=i,first=prior[i].tolist(),second=w[i].tolist(),
            wins=[a for a in arms if i in wins[a]],original_stage=int(role[i]))
    print(r['seed'],out['gain'],headroom,len(score['dependent']),flush=True)
    return out


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('record','verify')
    from formalgen.lean_certifier import certify_lean_source
    cert = certify_lean_source((HOME/'RebidLimits.lean').read_text())
    assert cert.passed and cert.status=='lean_kernel_verified',cert.compiler_output
    print('Post-score support and ceiling proof',cert.certificate_sha256,flush=True)
    rec,gate,ledger = (read(k) for k in ('records','gate','ledger'))
    assert rec['archive']==sha256(FILE.read_bytes()).hexdigest()
    assert rec['dispatch']==[r['seed'] for r in rec['rows']]==list(range(227097,235097,1000))
    disk,_ = HoloDriveV5.mount(FILE,master_nonce=NONCE,full_audit=True)
    try:
        programs(disk)
        outputs = [verify(r,disk,ledger['arms']) for r in rec['rows']]
    finally:
        disk.close()
    for key,p in rec['panels'].items():
        start = int(key.split('-')[-1])
        rows = [r for r in rec['rows'] if r['seed'] in (start,start+1000)]
        assert len(rows)==2 and sum(r['n'] for r in rows)==p['live']
        for field in ('totals','retries','recovered','displaced'):
            assert all(sum(r['score'][field][k] for r in rows)==v for k,v in p[field].items())
        t,g = p['totals'],gate['rows'][key]
        d = sum(len(r['score']['dependent']) for r in rows)
        assert d==p['dependent']
        assert g['candidate']['value']==t['expand']
        assert g['baseline']['value']==max(v for k,v in t.items() if k!='expand')
        assert g['signal']==max(0,t['expand']-max(t[k] for k in ('linear','success','shuffle','rotate','rollback')))
        assert g['valid']==(d>=2 and t['expand']>=t['unopened']+4 and t['expand']>=t['rollback']+2)
    raw = (json.dumps(outputs,sort_keys=True,separators=(',',':'))+'\n').encode()
    dest = HOME/'rebid_audit.json'
    if mode=='record':
        with dest.open('xb') as f:
            f.write(raw)
    assert dest.read_bytes()==raw
    unique = [0,0]
    for r in rec['rows']:
        calls = r['calls']
        dep = set(r['score']['dependent'])
        print(r['seed'],'registered',sorted(dep),'survive removing second update from proposals',
              sorted(dep.intersection(calls['rollback']['wins'])),
              'survive rotated allocation',sorted(dep.intersection(calls['rotate']['wins'])))
        for i,(a,b) in enumerate([('expand','linear'),('linear','expand')]):
            unique[i] += len(set(calls[a]['wins'])-set(calls[b]['wins']))
    print('Expanded-only, linear-only',unique,'fixed-proposal ceiling',
          sum(o['ceiling_over_new'] for o in outputs))
    print('Development pairs, fresh sealed questions, exact returns, controls and gate verified.')


if __name__=='__main__':
    main(sys.argv[1])
