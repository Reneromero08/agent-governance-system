"""Diagnostic audit of a stopped run. Decode archived actions. Never execute a search.

FRAME: readout
OFF-FRAME: match native forward predictions after a CatOS precision change
CARRIER: catalytic_tape
REPRO: bash audit_resound.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn how to generate new calibration tapes from deployment errors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical V4 software fidelity study, widened calibration range, no installed changes
"""
from hashlib import sha256
import json
import sys

import numpy as np
import torch
import audit_weft as parent
import resound as calculus
from _lib.evidence.compass import move
from audit_afterimage import HOME,author,run,digest,HoloDriveV5
from audit_backcast import parts

FILE = HOME/'resound.holo'
NONCE = b'compass-100-demo'


def read(k):
    return json.loads((HOME/('resound_'+k+'.json')).read_text())


def decode(disk,key,receipt,seed):
    raw = disk.get_slot('recoup',key)
    assert sha256(raw).hexdigest()==receipt['wire']
    loan = np.random.default_rng([4701,len(raw)]).integers(0,256,len(raw),dtype=np.uint8)
    assert digest(loan)==receipt['loan']['pre_hash']==receipt['loan']['post_hash']
    frame = np.linalg.qr(np.random.default_rng(seed).normal(size=(32,32)))[0]
    v = np.frombuffer(raw,dtype='<f8').reshape(-1,32)@frame.T
    assert np.max(abs(v-np.rint(v)))<.01
    return np.rint(v.ravel()).astype('<i8')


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
            assert torch.isfinite(t).all()
            if role=='prior' or k in dict(m.named_parameters()):
                p.copy_(t)
        return m
    finally:
        disk.close()


def compact(d):
    return json.dumps(d,sort_keys=True,separators=(',',':')).encode()


def weight(disk,seed,frame,n):
    code = frame['code']
    data = decode(disk,f'edit{seed}_{code}',frame,seed+10*code+1)
    assert 0<=data.min() and data.max()<2**32
    p = data.astype('<u4').view('<i2')
    assert not p[n:].any() and np.min(p)>=-32767
    assert len(data)==32*frame['frames'] and frame['frames']==(n+63)//64<=16
    return p[:n]


R = 8589934592
ARMS = ('learn','twice','freeze','rotate','erase','random','axes','posterior',
        'failure','residual','sequence','normal')


def training(disk):
    info = read('training')
    seal = info.pop('seal')
    raw = disk.get_slot('recoup','training')
    assert sha256(raw).hexdigest()==seal and raw==compact(info)
    number = 0
    parents = list(range(5235098,5239098,1000))
    for i,stage in enumerate(info['history']):
        packet = decode(disk,'programlaw'+str(i),stage['frame'],1000001+i).astype('<u4')
        assert digest(packet)==stage['frame']['body']
        terms = packet.view('<i4')
        assert len(packet)==128 and terms[:4].tolist()==stage['law'] and not terms[4:].any()
        assert 1<=sum(abs(terms[:4]))<=2
        scores = stage['candidates']
        if scores:
            assert len(scores)==11
            assert [v['law'] for v in scores[:4]]==np.eye(4,dtype=int).tolist()
            v = np.array(max(scores[:4],key=lambda k:k['total'])['law'])
            assert [s['law'] for s in scores[4:]]==[(v+t).tolist() for t in
                    np.vstack((np.eye(4),-np.eye(4))) if (v+t).any()]
            for law in scores:
                assert [x['seed'] for x in law['trials']]==parents
                assert sum(x['score'] for x in law['trials'])==law['total']
                number += 16*len(law['trials'])
            winner = max(scores,key=lambda s:s['total'])
            assert winner['law']==stage['law']
            if i==0:
                number += 16*len(parents)
                parents = [x['seed'] for x in winner['trials'] if x['previous']<x['quality']<128]
        else:
            assert not parents
    assert number==info['probes']<=2048
    return [r['law'] for r in info['history']]


def derivative(c,h,radius,seed):
    # The native derivative is shared with the score. Test an independent
    # central difference through a numpy chain of unrounded matrix actions.
    base,j = calculus.linearize(c,h)
    step_vector = np.random.default_rng(seed).uniform(-1.,1.,len(radius))
    def value(sign):
        from copy import deepcopy
        m = deepcopy(c)
        v = radius*step_vector*(sign*128/np.sqrt(3))
        offset = 0
        for p in parent.params(m):
            p.add_(torch.from_numpy(v[offset:offset+p.numel()]).reshape(p.shape))
            offset += p.numel()
        assert offset==len(v)
        x = np.tile(R*np.eye(2*m.d_half),(64,1,1))
        for i,b in enumerate(parts(m,h)):
            a,d = np.split(x,2,axis=2)
            if i%2:
                a += d@b
            else:
                d += a@b
        return x
    np.testing.assert_allclose(value(0),base,rtol=1.e-10,atol=.001)
    num = (value(1)-value(-1))/256.
    diff = float(np.linalg.norm(num-j@step_vector)/max(1.,np.linalg.norm(num)))
    assert diff<2.e-6
    return base,j,diff


def scheduled(disk,seed,code,n):
    # Reconstruct the exact log entries and compare the entire log against
    # the hash committed in V5 before the fresh forecast hashes.
    raw = disk.get_slot('recoup',f'query{seed}_{code}')
    assert len(raw)==4128
    key = seed+100000+10*code
    a = np.linalg.qr(np.random.default_rng(key).normal(size=(32,32)))[0]
    vals = np.frombuffer(raw[32:],'<f8').reshape(16,32)@a.T
    assert np.max(abs(vals-np.rint(vals)))<.125
    got = np.rint(vals).astype('<i8')
    assert not got[:,n:-1].any() and np.max(abs(got[:,:n]))<=R
    ids,q = got[:,-1],got[:,:n]
    rec = dict(digest=sha256(raw).hexdigest(),key=key,loan=move(raw)[1],prediction=raw[:32].hex())
    edit = disk.get_slot('recoup',f'edit{seed}_{code}')
    frame = dict(code=code,wire=sha256(edit).hexdigest(),loan=move(edit)[1],frames=len(edit)//256)
    return ids,q,dict(ids=ids.tolist(),tapes=q.tolist(),question=rec,frame=frame)


def independent_fit(g,response,p):
    # Independent augmented least squares via QR, including the ridge penalty.
    from scipy.linalg import qr,solve_triangular
    # Ridge on the dual with 4 I appended. Its Gram is G G^T + 16 I.
    _,upper = qr(np.vstack((g.T,4*np.eye(len(g)))),mode='economic')
    z = solve_triangular(upper.T,response,lower=True)
    coef = g.T@solve_triangular(upper,z)
    units = np.clip(coef/np.sqrt(3.),-1.,1.)*32767
    err = float(np.max(abs(units-p)))
    assert err<.5001,err
    return err


def validate(r,disk):
    seed = r['seed']
    a,c = model(r,'prior'),model(r,'deployed')
    h,w = sample(r)
    x = run(a,h,w,False)
    r.update(origin=digest(w),endpoint=digest(x))
    assert np.array_equal(run(a,h,x,True),w)
    altered = w.copy()
    altered[:,0] += 1
    assert (run(a,h,altered,False)!=x).any(1).all()
    radius,_ = parent.fields(c,a)
    assert np.array_equal(parent.flatten(a).astype('f4'),parent.flatten(c))
    base,j,rel = derivative(c,tuple(t[:64] for t in h),radius,seed)
    zero = np.zeros(len(radius),'<i2')
    val = slice(64,192)
    def accuracy(m):
        y = run(m,tuple(t[val] for t in h),w[val],False)
        return int((y==x[val]).all(1).sum())
    initial = accuracy(c)
    logs = {a:[] for a in ARMS}
    r.update(initial=initial,logs=logs)
    final = dict(canonical=zero,rollback=zero)
    questions,errors,arms = {},[],{}
    for k,kind in enumerate(ARMS,1):
        quality,p = initial,zero
        seen = set()
        batches,targets = [],[]
        questions[kind] = []
        active = quality<128
        for wave in (1,2):
            if not active:
                break
            code = 10*k+wave
            ids,q,row = scheduled(disk,seed,code,2*r['width'])
            logs[kind].append(row)
            assert len(set(ids))==16 and ids.min()>=0 and ids.max()<64 and not set(ids)&seen
            seen.update(ids)
            questions[kind].append({(int(i),*v.tolist()) for i,v in zip(ids,q,strict=True)})
            if kind=='normal':
                assert np.max(abs(q))==r['limit']
            elif kind=='axes':
                assert (np.count_nonzero(q,axis=1)==1).all() and (q.max(1)==R).all()
            else:
                assert (abs(q)==R).all()
            hu = tuple(t[ids] for t in h)
            src = parent.change(c,p,radius)
            pred,y = run(src,hu,q,False),run(a,hu,q,False)
            assert np.array_equal(run(a,hu,y,True),q)
            assert digest(pred)==row['question']['prediction'],(seed,code,'prediction')
            row.update(response=digest(y),hits=int((pred==y).all(1).sum()))
            v = q.astype(float)/R
            targets.extend((y-np.einsum('ni,nij->nj',v,base[ids])).ravel())
            batches.append(np.einsum('ni,nijk->njk',v,j[ids]).reshape(-1,len(p)))
            assert row['frame']['code']==code
            packet = weight(disk,seed,row['frame'],len(p))
            errors.append(independent_fit(np.vstack(batches),np.array(targets),packet))
            test = accuracy(parent.change(c,packet,radius))
            row.update(previous=quality,quality=test,accepted=test>quality)
            if row['accepted']:
                p,quality = packet,test
                if wave==1 and kind=='learn':
                    final['rollback'] = p
            active = row['accepted'] and quality<128
        assert not active or len(logs[kind])==2
        final[kind] = p
        arms[kind] = len(seen)
    plan = disk.get_slot('recoup','schedule'+str(seed))
    assert json.loads(plan)==dict(log=sha256(compact(logs)).hexdigest(),
                                  packets={k:digest(v) for k,v in final.items()})
    stamps = disk.get_slot('recoup','forecasts'+str(seed))
    r.update(seals=[sha256(v).hexdigest() for v in (plan,stamps)],forecasts=json.loads(stamps))
    assert set(r['forecasts'])==set(final)|{'lossless'}
    test = np.arange(192,1216)
    r.update(input_digest=digest(w[test]))
    ht = tuple(t[test] for t in h)
    wins,forecasts = {},{}
    for k in (*final,'lossless'):
        m = a if k=='lossless' else parent.change(c,final[k],radius)
        pred = run(m,ht,w[test],False)
        assert digest(pred)==r['forecasts'][k]
        assert np.array_equal(run(m,ht,pred,True),w[test])
        ok = (pred==x[test]).all(1)
        assert np.array_equal(ok,(run(m,ht,x[test],True)==w[test]).all(1))
        wins[k] = set(test[ok].tolist())
        forecasts[k] = pred
    assert len(wins['lossless'])==1024
    total = {k:len(v) for k,v in wins.items()}
    pairs = {k:[len(wins['learn']-v),len(v-wins['learn'])] for k,v in wins.items()}
    diff = {}
    for k in ('twice','freeze'):
        l,b = questions['learn'],questions[k]
        assert l[:1]==b[:1] and len(l)==len(b)
        diff[k] = 0 if len(l)<2 else len(l[1]-b[1])
    unique = wins['learn']-wins['twice']-wins['freeze']-wins['rollback']
    reverse = (wins['twice']&wins['freeze']&wins['rollback'])-wins['learn']
    chain = bool(len(logs['learn'])==2 and logs['learn'][1]['accepted'] and all(diff.values()) and unique)
    r.update(score=dict(total=total,pairs=pairs,unique=sorted(unique),reverse=sorted(reverse),
                        changed=diff,chain=chain))
    print(seed,'changed',diff,'unique',len(unique),'chain',chain,flush=True)
    return dict(seed=seed,derivative=rel,qr_error_units=max(errors,default=0.),probes=arms,
                changes={k:int((forecasts['learn']!=v).any(1).sum()) for k,v in forecasts.items()},
                chain=chain,unique=sorted(unique),reverse=sorted(reverse))


# Console output from the single attempt, in ledger order. These
# observations never enter any selector, measurement or adjustment.
PRINTED = [
    [2965,2993,2998,2920,3043,2990,2963,2959,2981,2960,2993,1700,2592,1689,4096],
    [4084,4085,4086,4085,4085,4088,4073,4082,4065,4086,4070,2167,4016,2163,4096],
]


def panel(rows,idx):
    total = {a:sum(r['score']['total'][a] for r in rows)
             for a in (*ARMS,'rollback','canonical','lossless')}
    assert list(total.values())==PRINTED[idx]
    logs = [v for r in rows for vs in r['logs'].values() for v in vs]
    frames = sum(v['frame']['frames'] for v in logs)
    assert frames==(1222,282)[idx] and len(logs)==94
    chains = sum(r['score']['chain'] for r in rows)
    assert chains==(4,1)[idx]
    return dict(total=total,chains=chains,physical=768+16*len(logs),frames=frames,
                best=max((*ARMS[1:],'rollback','canonical'),key=total.get),
                calibration={k:768+16*sum(len(r['logs'][k]) for r in rows) for k in ARMS})


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('record','verify')
    ledger = read('ledger')
    hashes = {'resound.holo':'6b4c391275e0357a77330f31434d0314d3dd43fbf0306a55012ac922a242f8c2',
              'resound_training.json':'97f5c09b2c717b7b2328c71b6887608ca4a42739d166792be86ad81ab412493e',
              'resound_interrupt.json':'2354fdd9b80942c1f467ae80f6c92f013bdffcede2e9afb6d6385dd28219674b',
              'resound_ledger.json':'8e54879360827cbefda664e46585b76125708d588fed109d8943e0bedc192fd7'}
    for name,h in hashes.items():
        assert sha256((HOME/name).read_bytes()).hexdigest()==h
    assert read('interrupt')['error']=='input drift'
    assert not any((HOME/f'resound_{k}.json').exists() for k in ['records','cost','gate'])
    assert ledger['arms']==[*ARMS,'rollback','canonical','lossless']
    assert [r[0] for r in ledger['manifest']]==list(range(251100,259100,1000))
    rows,outcomes = [],[]
    disk,_ = HoloDriveV5.mount(FILE,master_nonce=NONCE,full_audit=True)
    try:
        laws = training(disk)
        for seed,role,family,d,t,n,limit in ledger['manifest']:
            g = json.loads(disk.get_slot('block'+str(seed),'origin'))
            r = dict(seed=seed,role=role,family=family,width=d,steps=t,n=n,limit=limit,
                     bank=dict(prior=g,deployed=g+1))
            outcomes.append(validate(r,disk))
            rows.append(r)
    finally:
        disk.close()
    panels = {key:panel(rows[4*i:4*i+4],i) for i,key in enumerate(
              ('ordinary-resound-251100','odd-resound-255100'))}
    raw = compact(dict(status='diagnostic only, stopped for input drift',hashes=hashes,
                       laws=laws,rows=rows,checks=outcomes,panels=panels))+b'\n'
    dest = HOME/'resound_audit.json'
    if mode=='record':
        with dest.open('xb') as f:
            f.write(raw)
    assert dest.read_bytes()==raw
    print('Stopped archive verified. No gate result or new trials.')


if __name__=='__main__':
    main(sys.argv[1])
