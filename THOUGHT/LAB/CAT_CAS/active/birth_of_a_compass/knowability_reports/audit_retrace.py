"""Recompute native integer histories, packet decisions, paid work and holdouts independently.

FRAME: readout
OFF-FRAME: recover prior native paths and improve later loan returns from a fixed log
CARRIER: catalytic_tape
REPRO: bash audit_retrace.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether a learned observer opens a previously unreadable experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software controllers and a forward-only service, no deployed change
"""
from hashlib import sha256
import json
import sys

import numpy as np
import torch
import audit_weft as parent
from audit_afterimage import HOME,author,run,digest,HoloDriveV5
from audit_backcast import parts,step,path

FILE = HOME/'retrace.holo'
NONCE = b'compass-098-demo'


def read(k):
    return json.loads((HOME/('retrace_'+k+'.json')).read_text())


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
            ref = r['bank']['source' if role=='prior' else 'recipient']
            assert digest(t.numpy())==ref[k]
            if role=='prior' or k in dict(m.named_parameters()):
                p.copy_(t)
        return m
    finally:
        disk.close()


def compact(d):
    return json.dumps(d,sort_keys=True,separators=(',',':')).encode()


def observer(m,h,q,y,truth):
    f,z = [q],[]
    ms = parts(m,h)
    n,d = q.shape[0],q.shape[1]//2
    local = []
    for i,b in enumerate(ms):
        src = f[-1][:,d:] if i%2 else f[-1][:,:d]
        val = np.einsum('bi,bij->bj',src,b)
        z.append(val-np.rint(val))
        f.append(f[-1]+step(f[-1],i,b))
        real = truth[:,i]
        local.append((real+step(real,i,b)!=truth[:,i+1]).any(1))
    rev = [y]
    for i,b in reversed(list(enumerate(ms))):
        rev.append(rev[-1]-step(rev[-1],i,b))
    fail = np.stack(local,1)
    ix = np.arange(len(ms))
    lo = np.where(fail,ix,len(ms)).min(1)
    hi = np.where(fail,ix,-1).max(1)
    assert lo.shape==hi.shape==(n,)
    return np.stack(f,1),np.stack(rev[::-1],1),z,lo,hi


def eligible(left,right,truth):
    # Rebuild a seam by checking the two halves separately. Also compute
    # the exact set of expressible true trajectories from the error locations.
    f,_,z,first,_ = left
    _,b,_,_,last = right
    n,_,width = f.shape
    d = width//2
    costs,cuts = np.full(n,np.inf),np.full(n,-1)
    bound,real = np.zeros(n,bool),np.zeros(n,bool)
    for i,res in enumerate(z):
        change = b[:,i+1]-f[:,i+1]
        src,dst = (change[:,d:],change[:,:d]) if i%2 else (change[:,:d],change[:,d:])
        sign = np.sum(dst*res,axis=1)
        same = ~src.any(1)
        one = same&(abs(dst).sum(1)==1)&(sign>=.375)
        exact = same&~dst.any(1)
        price = np.where(exact,-1.,np.where(one,.5-sign,np.inf))
        won = price<costs
        costs[won],cuts[won] = price[won],i
        bound |= (i<=first)&(last<=i)&(exact|one)
        real |= ((f[:,:i+1]==truth[:,:i+1]).all((1,2))&
                 (b[:,i+1:]==truth[:,i+1:]).all((1,2))&(exact|one))
    assert np.array_equal(real,bound)
    return costs,cuts,bound


def recover(models,h,q,y,truth,logs):
    bank = []
    residual = np.ones(len(q),bool)
    checks = []
    for k,r in enumerate(logs):
        bank.append(observer(models[k],h,q,y,truth))
        best = {}
        diag,recoverable,single = set(),set(),set()
        pairs = [(a,b) for a in range(k+1) for b in range(k+1) if max(a,b)==k]
        assert sorted(map(tuple,r['agenda']))==pairs and r['examined']==residual.sum()
        for a,b in pairs:
            costs,cuts,possible = eligible(bank[a],bank[b],truth)
            recoverable.update(np.flatnonzero(possible&residual))
            if a==b:
                single.update(np.flatnonzero(possible&residual))
            for row in np.flatnonzero(residual&np.isfinite(costs)):
                if a==b:
                    diag.add(row)
                cand = (costs[row],a,b,cuts[row])
                if row not in best or cand<best[row]:
                    best[row] = cand
        assert sorted(best)==[p[0] for p in r['paths']]
        correct,strict,example = set(),set(),None
        for row,a,b,t,has,fp,nlabels in r['paths']:
            assert (a,b,t)==best[row][1:] and has==(row in diag)
            full = np.vstack([bank[a][0][row,:t+1],bank[b][1][row,t+1:]])
            assert digest(full)==fp
            if np.array_equal(full,truth[row]):
                correct.add(row)
                if not has and nlabels:
                    strict.add(row)
                    if example is None:
                        example = dict(row=row,left=a,right=b,cut=t,labels=nlabels,
                            left_first_error=int(bank[a][3][row]),right_last_error=int(bank[b][4][row]))
            residual[row] = False
        assert correct<=recoverable and strict<=recoverable-single
        checks.append(dict(inspected=r['examined'],proposed=len(best),correct=len(correct),
            expressible=len(recoverable),diagonal=len(single),mixed=len(strict),example=example,
            lost_to_choice=len(recoverable-correct),unexpressed=int(residual.sum())))
    return checks


def verify(r,disk,arms):
    seed = r['seed']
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
    qmat = np.linalg.qr(np.random.default_rng(seed).normal(size=(32,32)))[0]
    score,logs = r['score'],r['logs']
    def slot(name,index):
        raw = disk.get_slot('recoup',name)
        assert sha256(raw).hexdigest()==r['seals'][index]
        return json.loads(raw)

    def call(k,seal,m,ids):
        rec = r['calls'][k]
        assert rec['ids']==ids.tolist()==seal[k]['ids']
        hk = tuple(t[ids] for t in h)
        q = run(m,hk,x[ids],True)
        assert digest(q)==rec['proposal']==seal[k]['proposal']
        packed = np.zeros((len(ids),32))
        packed[:,:q.shape[1]] = q
        assert digest(packed@qmat)==rec['wire']
        y = run(a,hk,q,False)
        assert digest(y)==rec['reply']
        ok = (y==x[ids]).all(1)
        assert np.array_equal(ok,(q==w[ids]).all(1)) and ids[ok].tolist()==rec['wins']
        return q,y

    opening = slot(f'wave{seed}_0',0)
    q,y = call('start',opening,c,np.arange(1280))
    schedule = slot('schedule'+str(seed),1)
    assert sha256(compact(logs)).hexdigest()==schedule['reads']
    assert schedule['log']==[digest(q),digest(y),digest(torch.stack(h)[:,:1280].numpy()),
                              {k:digest(t.numpy()) for k,t in c.state_dict().items()}]
    hf,hv,ht = [tuple(t[s] for t in h) for s in (slice(1024),slice(1024,1280),slice(1280,None))]
    truth = np.concatenate([q[:1024,None],path(parts(a,hf),q[:1024])[0]],1)
    assert np.array_equal(truth[:,-1],y[:1024])
    hashes = [digest(xi) for xi in truth]
    assert score['truth']==sha256(compact(hashes)).hexdigest()
    initial = {p[0] for p in logs['queue'][0]['paths']}
    assert score['opaque']==1024-len(initial)
    zero = np.zeros(len(radius),dtype='<i2')
    final = dict(canonical=zero)
    checks = []
    kinds = ('queue','self','replace','rotate','sample','joint')
    def validation(m):
        return int((run(m,hv,q[1024:],False)==y[1024:]).all(1).sum())

    for kind in kinds:
        models,packets = [c],[zero]
        previous,seen = validation(c),set()
        assert len(logs[kind])<=5 and sum(len(s.get('agenda',[])) for s in logs[kind])<=25
        for k,s in enumerate(logs[kind]):
            assert k==len(models)-1 and previous==s['previous']
            if kind!='joint':
                wrong,found,mixed = [],[],[]
                for i,lft,rgt,t,diag,fp,nlabels in s['paths']:
                    assert (i not in seen or kind=='replace') and max(lft,rgt)==k
                    if hashes[i]!=fp:
                        wrong.append(i)
                    elif i not in initial|seen and nlabels:
                        found.append(i)
                        if lft!=rgt and not diag:
                            mixed.append(i)
                    seen.add(i)
                assert score['paths'][kind][k]==dict(wrong=wrong,found=found,mixed=mixed,
                                                     accepted=s['accepted'])
            if 'frame' not in s:
                assert not s['accepted'] and s['stop'] in ('empty','no labels')
                continue
            frame = s['frame']
            key = kinds.index(kind)*10+k+1
            assert key==frame['code'] and frame['frames']==(len(radius)+31)//32<=16
            p = decode(disk,f'edit{seed}_{key}',frame,seed+10*key+1)
            assert np.max(abs(p))<=32767 and not p[len(radius):].any()
            p = p[:len(radius)].astype('<i2')
            m = parent.change(c,p,radius)
            value = validation(m)
            assert value==s['quality'] and (value>previous)==s['accepted']
            if s['accepted']:
                previous = value
                packets.append(p)
                models.append(m)
        final[kind] = packets[-1]
        if kind=='queue':
            checks = recover(models,hf,q[:1024],y[:1024],truth,logs[kind])
            final.update(first=packets[min(1,len(packets)-1)],rollback=packets[max(0,len(packets)-2)])
        last = set()
        for m,delta in zip(models,score['changes'][kind],strict=True):
            correct = set(np.flatnonzero((run(m,ht,x[1280:],True)==w[1280:]).all(1)))
            assert [len(correct),len(correct-last),len(last-correct)]==delta
            last = correct
        assert len(last)==score['total'][kind]
    assert {k:digest(p) for k,p in final.items()}==schedule['programs']
    terminal = slot(f'wave{seed}_1',2)
    for k in arms:
        call(k,terminal,parent.change(c,final[k],radius),np.arange(1280,2304))
        assert len(r['calls'][k]['wins'])==score['total'][k]
    rounds = score['paths']['queue']
    use = [bool(t['found'] and t['accepted']) for t in rounds[1:]]
    assert any(a and b for a,b in zip(use,use[1:]))==score['chain']
    assert sum(t['mixed'] for t,s in zip(checks,rounds,strict=True) if s['accepted'])==score['mixed']
    # Independent of the competition, test which later exact discoveries
    # could be read by the single observer procedure with its own ancestry.
    discoveries = {k:{i for s in v if s['accepted'] for i in s['found']}
                   for k,v in score['paths'].items()}
    extra = discoveries['queue']-(discoveries['self']|discoveries['replace'])
    print(seed,len(initial),len(discoveries['queue']),len(extra),flush=True)
    return dict(seed=seed,rounds=checks,absent_in_both=sorted(extra))


def consequences(rows,outputs):
    # Post-score diagnostics only. Do not refit, rescore or open new data.
    from collections import Counter
    counts = Counter()
    for r in rows:
        paths = r['score']['paths']
        initial = set(paths['queue'][0]['wrong'])
        counts['initial'] += len(initial)
        last = r['cost']['replace']['accepted']-1
        assert last>=0
        latest = set(paths['replace'][last]['wrong'])
        included = {p[0] for p in r['logs']['replace'][last]['paths']}
        assert initial<=included
        counts['corrected'] += len(initial-latest)
        counts['other_errors'] += len(latest-initial)
        mixed = {i for s in paths['queue'] if s['accepted'] for i in s['mixed']}
        other = set()
        for a,rounds in paths.items():
            counts[a+'_mixed'] += sum(len(s['mixed']) for s in rounds if s['accepted'])
            if a in ('self','replace'):
                other.update(i for s in rounds if s['accepted'] for i in s['found'])
        counts['also_seen'] += len(mixed&other)
        for i,t in enumerate(paths['queue']):
            counts['wrong'] += len(t['wrong'])
            counts['new'] += len(t['found'])
            counts['accepted'] += len(t['found'])*t['accepted']
            if i:
                assert all(max(p[1:3])==i for p in r['logs']['queue'][i]['paths'])
    assert [counts[k] for k in ('initial','corrected','other_errors','queue_mixed','self_mixed',
            'replace_mixed','sample_mixed','rotate_mixed','also_seen','wrong','new','accepted')]==[
            83,82,1,7,0,0,172,49,5,96,2449,2424]
    assert [sum(t[k] for x in outputs for t in x['rounds']) for k in
            ('proposed','correct','expressible','diagonal','lost_to_choice')]==[8162,8066,8095,8088,29]
    print(dict(counts))


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('record','verify')
    from formalgen.lean_certifier import certify_lean_source
    cert = certify_lean_source((HOME/'RetraceLimits.lean').read_text())
    assert cert.passed and cert.status=='lean_kernel_verified',cert.compiler_output
    rec,gate,ledger = (read(k) for k in ('records','gate','ledger'))
    assert rec['archive']==sha256(FILE.read_bytes()).hexdigest()
    assert rec['dispatch']==[r['seed'] for r in rec['rows']]==list(range(235098,243098,1000))
    disk,_ = HoloDriveV5.mount(FILE,master_nonce=NONCE,full_audit=True)
    try:
        outputs = [verify(r,disk,ledger['arms']) for r in rec['rows']]
    finally:
        disk.close()
    for key,p in rec['panels'].items():
        rows = [r for r in rec['rows'] if key.startswith(r['family']+'-')]
        assert len(rows)==4
        assert p['physical']==sum(len(c['ids']) for r in rows for c in r['calls'].values())==41984
        t,g = p['total'],gate['rows'][key]
        assert all(sum(r['score']['total'][k] for r in rows)==v for k,v in t.items())
        assert g['candidate']['value']==t['queue']
        assert g['baseline']['value']==max(v for k,v in t.items() if k!='queue')
        assert g['signal']==max(0,t['queue']-max(t[k] for k in ('first','self','rotate','rollback')))
        assert sum(r['score']['chain'] for r in rows)==p['chains']
        assert sum(r['score']['mixed'] for r in rows)==p['mixed']
        assert g['valid']==(p['mixed']>=4 and p['chains']>=2)
    consequences(rec['rows'],outputs)
    raw = compact(outputs)+b'\n'
    dest = HOME/'retrace_audit.json'
    if mode=='record':
        with dest.open('xb') as f:
            f.write(raw)
    assert dest.read_bytes()==raw
    print('Exact returns, validation, hidden paths, prefix/suffix test, seals and gate verified.')


if __name__=='__main__':
    main(sys.argv[1])
