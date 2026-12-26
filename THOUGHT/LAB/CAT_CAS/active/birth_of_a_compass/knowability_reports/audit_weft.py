"""Independent V5 decoding and integer trajectory audit without the fitted controller.

FRAME: readout
OFF-FRAME: one paid return per loan on a shared reversible sender
CARRIER: catalytic_tape
REPRO: bash audit_weft.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer a learned inverse into the next experiment across loans
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software with a forward service and local weight updates only
"""
from copy import deepcopy
from hashlib import sha256
import json
import sys

import numpy as np
import torch
from audit_afterimage import HOME,author,run,digest,HoloDriveV5

FILE = HOME/'weft.holo'
NONCE = b'compass-096-demo'


def read(k):
    return json.loads((HOME/('weft_'+k+'.json')).read_text())


def source(r,role):
    disk,_ = HoloDriveV5.mount(FILE,master_nonce=NONCE,
        generation=r['bank'][role],full_audit=True)
    try:
        m = author(r)
        arrays = disk.load_state_dict_numpy('block'+str(r['seed']),verify=True,zero_copy=False)
        ref = r['bank']['source' if role=='prior' else 'recipient']
        for name,x in m.state_dict().items():
            val = torch.from_numpy(arrays[name].copy()).to(x.dtype)
            assert digest(val.numpy())==ref[name]
            if role=='prior' or name in dict(m.named_parameters()):
                x.copy_(val)
        return m
    finally:
        disk.close()


def params(m):
    return [x for k,x in m.named_parameters() if not k.endswith('2.bias')]


def flatten(m):
    return np.concatenate([x.numpy().ravel() for x in params(m)])


def change(c,p,radius):
    out = deepcopy(c)
    values = flatten(c)+radius*(p.astype(float)/32767.)
    j = 0
    for v in params(out):
        v.copy_(torch.from_numpy(values[j:j+v.numel()].reshape(v.shape)))
        j += v.numel()
    assert j==len(values)
    assert np.array_equal(values.astype('f4'),flatten(c))
    return out


def frame(disk,r,n,names,wave):
    info = r['frames'][wave-1]
    raw = disk.get_slot('recoup',f"edit{r['seed']}_{wave}")
    assert sha256(raw).hexdigest()==info['wire']
    frames = (n+31)//32
    assert frames<=20 and info['frames']==frames and len(raw)==len(names)*frames*256
    loan = np.random.default_rng([4701,len(raw)]).integers(0,256,len(raw),dtype=np.uint8)
    assert digest(loan)==info['loan']['pre_hash']==info['loan']['post_hash']
    q = np.linalg.qr(np.random.default_rng(r['seed']+10*wave+1).normal(size=(32,32)))[0]
    x = (np.frombuffer(raw,'<f8').reshape(-1,32)@q.T).reshape(len(names),-1)
    assert np.max(np.abs(x-np.rint(x)))<.125 and np.max(abs(x))<32767.5
    p = np.rint(x).astype('<i2')
    assert not p[:,n:].any()
    return dict(zip(names,p[:,:n],strict=True))


def fields(c,a):
    x = flatten(c).astype('f4')
    radius = .49*np.minimum(np.nextafter(x,np.float32(np.inf)).astype(float)-x,
                            x.astype(float)-np.nextafter(x,np.float32(-np.inf)))
    assert (radius>0).all()
    return radius,(flatten(a)-x)/radius


def check_updates(r,packets,names):
    for a in names:
        for k in range(2):
            rec = r['updates'][k][a]
            if rec['fits']:
                assert rec['accepted']==(a=='always' or rec['trial']>rec['before'])
            else:
                assert a=='canonical' or (k==1 and a=='frozen')
            assert rec['fits']<=2
            if not rec['accepted']:
                assert np.array_equal(packets[k][a],packets[k+1][a])
    assert np.array_equal(packets[2]['frozen'],packets[1]['adaptive'])
    assert all(np.array_equal(packets[1][a],packets[1]['adaptive'])
               for a in ('passive','blind','frozen','fixed','easy','uncertain'))

def audit(r,disk,names):
    seed,d,n = r['seed'],r['width'],r['n']
    rng = np.random.default_rng(seed)
    h = tuple(torch.from_numpy(rng.standard_normal((n,r['steps'],3))*3.).unbind(1))
    w = rng.integers(-r['limit'],r['limit']+1,(n,2*d))
    c,a = source(r,'deployed'),source(r,'prior')
    x = run(a,h,w,False)
    assert digest(w)==r['origin'] and digest(x)==r['endpoint']
    assert np.array_equal(run(a,h,x,True),w)
    bad = w.copy()
    bad[:,0] += 1
    assert (run(a,h,bad,False)!=x).any(1).all()
    assert np.array_equal(flatten(a).astype('f4'),flatten(c))
    radius,truth = fields(c,a)
    p = [{name:np.zeros(len(radius),dtype='<i2') for name in names}]
    p.extend(frame(disk,r,len(radius),names,j) for j in (1,2))
    check_updates(r,p,names)
    models,cache = {},{}
    wins = {a:np.zeros(n,dtype=bool) for a in names}
    selected = {a:np.array(r['selected'][a]) for a in names}
    ids0 = np.arange(512)
    for name,ids in selected.items():
        assert len(np.unique(ids))==len(ids)==256 and ids.min()>=512 and ids.max()<1536
    assert np.array_equal(selected['adaptive'],selected['frozen'])
    assert np.array_equal(selected['adaptive'],selected['passive'])
    assert np.array_equal(selected['fixed'],np.arange(512,768))
    qmat = np.linalg.qr(np.random.default_rng(seed).normal(size=(32,32)))[0]
    probes,terminal = {},{}
    for k,receipt in enumerate(r['waves']):
        data = disk.get_slot('recoup',f'wave{seed}_{k}')
        assert sha256(data).hexdigest()==receipt['seal']
        seal = json.loads(data)
        seen = set()
        for arm in names:
            s = selected[arm]
            idx = (ids0,s,np.setdiff1d(np.arange(512,n),s))[k]
            code = p[k][arm if k!=1 or arm!='passive' else 'canonical']
            model_id = digest(code)
            if model_id not in models:
                models[model_id] = change(c,code,radius)
            key = (digest(idx),model_id)
            if key not in cache:
                cond = tuple(t[idx] for t in h)
                guess = run(models[model_id],cond,x[idx],True)
                assert np.array_equal(run(models[model_id],cond,guess,False),x[idx])
                z = run(a,cond,guess,False)
                ok = (guess==w[idx]).all(1)
                assert np.array_equal((z==x[idx]).all(1),ok)
                signal = np.zeros((len(idx),32))
                signal[:,:2*d] = guess
                cache[key] = guess,z,ok,digest(signal@qmat)
            guess,z,ok,wire = cache[key]
            call = receipt['calls'][arm]
            assert digest(idx)==call['ids'] and digest(guess)==call['q']
            assert digest(z)==call['reply'] and call['wins']==idx[ok].tolist()
            assert call['wire']==wire and seal[arm]==dict(ids=digest(idx),q=digest(guess))
            wins[arm][idx] = ok
            seen.add((call['ids'],call['q']))
            if k==1:
                probes[arm] = guess
            if k==2:
                terminal[arm] = guess[-1024:]
        assert receipt['physical']==len(seen)*len(idx)
    changed = np.flatnonzero((probes['adaptive']!=probes['passive']).any(1))
    members = np.setdiff1d(selected['adaptive'],selected['blind'])
    assert len(changed)==r['score']['noncanonical'] and len(members)==r['score']['changed_members']
    for arm in names:
        assert int(wins[arm].sum())==r['score']['total'][arm]
        assert int(wins[arm][-1024:].sum())==r['score']['terminal'][arm]
    dep = wins['adaptive'].copy()
    dep[:1536] = False
    for arm in ('canonical','frozen','passive','blind'):
        dep &= ~wins[arm]
    if not(len(changed) and len(members) and all(u['adaptive']['accepted'] for u in r['updates'])):
        dep[:] = False
    assert np.flatnonzero(dep).tolist()==r['score']['dependent']
    entry = dict(seed=seed,dependent=int(dep.sum()),changed=len(changed),membership=len(members),
                 relative_l2=[round(float(np.linalg.norm(truth-b['adaptive']/32767.)/
                                   np.linalg.norm(truth)),8) for b in p],
                 terminal={k:int(v[-1024:].sum()) for k,v in wins.items()})
    if dep.any():
        j = int(np.flatnonzero(dep)[0])
        entry['example'] = dict(row=j,original=w[j].tolist(),
                                attempts={k:terminal[k][j-1536].tolist() for k in names})
    return entry


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('record','verify')
    rec,ledger,gate = [read(k) for k in ('records','ledger','gate')]
    assert rec['archive']==sha256(FILE.read_bytes()).hexdigest()
    assert rec['dispatch']==[r['seed'] for r in rec['rows']]==list(range(219096,227096,1000))
    disk,_ = HoloDriveV5.mount(FILE,master_nonce=NONCE,full_audit=True)
    output = []
    try:
        for r in rec['rows']:
            row = audit(r,disk,ledger['arms'])
            print(row['seed'],row['dependent'],row['relative_l2'],flush=True)
            output.append(row)
    finally:
        disk.close()
    for key,p in rec['panels'].items():
        group = [r for r in rec['rows'] if key.startswith(r['family']+'-')]
        for field in ('total','terminal'):
            assert all(sum(r['score'][field][k] for r in group)==v for k,v in p[field].items())
        a,b = p['total'],p['terminal']
        d = sum(len(r['score']['dependent']) for r in group)
        g = gate['rows'][key]
        assert p['dependent']==d
        assert g['candidate']['value']==a['adaptive']
        assert g['baseline']['value']==max(v for k,v in a.items() if k!='adaptive')
        assert g['valid']==(d>=2 and b['adaptive']-b['canonical']>=16 and b['adaptive']-b['frozen']>=8)
        assert g['signal']==max(0,a['adaptive']-max(a[k] for k in
            ('fixed','blind','passive','shuffle','frozen','no_crossing')))
    raw = (json.dumps(output,sort_keys=True,separators=(',',':'))+'\n').encode()
    target = HOME/'weft_audit.json'
    if mode=='record':
        with target.open('xb') as f:
            f.write(raw)
    assert target.read_bytes()==raw
    print('Verified every program, paid question, certification, dependency and gate.')


if __name__=='__main__':
    main(sys.argv[1])
