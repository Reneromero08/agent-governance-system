"""Independent integer replay and scalar program execution, sharing native local derivatives.

FRAME: readout
OFF-FRAME: predict which CatOS histories warrant paid reinterpretation
CARRIER: catalytic_tape
REPRO: bash audit_reopen.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer a learned experiment for retracting prior beliefs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded CPU service and locally simulated teachers, no deployed change
"""
from hashlib import sha256
import json
import sys

import numpy as np
import torch
import audit_weft as parent
import audit_retrace as retired
import retrace as calculus
import weft as wt
from audit_afterimage import HOME,author,run,digest,HoloDriveV5
from audit_backcast import parts,step,path

FILE = HOME/'reopen.holo'
NONCE = b'compass-099-demo'


def read(k):
    return json.loads((HOME/('reopen_'+k+'.json')).read_text())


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


ARMS = ('learn','twice','shuffle','rotate','withhold','conflict','opaque','uniform','full','unlimited')
FIT = np.arange(1024)


def fingerprint(v):
    return sha256(compact(v)).hexdigest()


def weight(disk,seed,frame,n):
    code = frame['code']
    data = decode(disk,f'edit{seed}_{code}',frame,seed+10*code+1)
    assert 0<=data.min() and data.max()<2**32
    p = data.astype('<u4').view('<i2')
    assert not p[n:].any() and np.min(p)>=-32767
    assert len(data)==32*frame['frames'] and frame['frames']==(n+63)//64<=16
    return p[:n]


def tree(raw,x):
    nodes = np.frombuffer(raw,'<f4').reshape(64,2)
    out = []
    for row in x:
        index = 0
        while True:
            assert index<31
            j,limit = nodes[index]
            assert j==int(j)
            if j==-1:
                out.append(float(limit))
                break
            assert 0<=j<x.shape[1]
            index = 2*index+1+int(row[int(j)]>limit)
    return np.array(out)


def rank(mode,x,programs,wave,seed):
    if mode in ('unlimited','full'):
        return FIT.tolist()
    if mode=='uniform':
        return np.random.default_rng(7000000+seed+wave).permutation(1024)[:512].tolist()
    if mode in ('opaque','conflict'):
        return sorted(range(1024),key=lambda i:(x[i,0] if mode=='opaque' else 0,-x[i,23]))[:512]
    name = 'first' if wave==1 or mode=='twice' else 'second'
    v = tree(programs[('sham' if mode=='shuffle' else '')+name],x)
    if mode=='rotate':
        v = np.roll(v,-512)
    return sorted(range(1024),key=lambda i:-v[i])[:512]


def summaries(slots,empty,counts,packet):
    # The derivatives come from the original native calculus. Independently
    # reconstruct row features and execute the cold policy with scalar branches.
    result = []
    m = packet.astype(float)*(np.sqrt(3.)/32767.)
    for i,s in enumerate(slots):
        g,t,y = s[2] if s else empty[i]
        z = g@m
        slack = (z-t)*y
        row = [int(s is not None),s[1] if s else 0,counts[i],len(t),sum(y>0),sum(slack<0)]
        for a in (t,z,np.abs(z),slack,np.clip(-slack,0,None),np.abs(slack)):
            row.extend((min(a),max(a),np.mean(a),np.sum(a)) if len(a) else [0]*4)
        result.append(row)
    return np.array(result,dtype='<f4')


def split(data,hist):
    offsets = np.r_[0,np.cumsum(hist)]
    return [tuple(z[a:b] for z in data) for a,b in zip(offsets,offsets[1:])]


def handles(slots):
    return [s[0] if s else None for s in slots]


class Audit:
    def __init__(self,disk,c,h,q,y,truth,seed,initial):
        self.disk,self.c,self.seed = disk,c,seed
        self.h,self.q,self.y = h,q,y
        self.truth = truth
        self.radius,_ = parent.fields(c,c)
        self.zero = np.zeros(len(self.radius),'<i2')
        sites = wt.sites(c,tuple(v[:1024] for v in h),torch.from_numpy(q[:1024]).double()/65536.)
        self.empty = split((sites.g,sites.t,-np.ones(len(sites.i))),np.bincount(sites.i,minlength=1024))
        assert initial['read']==FIT.tolist()
        self.start = self.read(c,FIT)
        assert handles(self.start)==initial['proposed'] and fingerprint(handles(self.start))==initial['ledger']
        self.first,self.value = self.validate(initial,0,self.quality(c),self.start)
        self.accepted = initial['accepted']
        self.committed = {}
        self.boundary = {}

    def quality(self,m):
        v = slice(1024,1280)
        return int((run(m,tuple(t[v] for t in self.h),self.q[v],False)==self.y[v]).all(1).sum())

    def validate(self,rec,code,old,trial):
        assert rec['frame']['code']==code and rec['previous']==old
        p = weight(self.disk,self.seed,rec['frame'],len(self.radius))
        answer = self.quality(parent.change(self.c,p,self.radius))
        assert rec['quality']==answer and (answer>old)==rec['accepted']
        data = [s[2] for s in trial if s]
        assert sum(len(t) for _,t,_ in data)==rec['labels']
        assert [digest(np.concatenate(v)) for v in zip(*data,strict=True)]==rec['evidence']
        return (p,answer) if answer>old else (self.zero,old)

    def read(self,m,ids):
        ids = np.asarray(ids)
        h = tuple(t[ids] for t in self.h)
        ms = parts(m,h)
        q,y = self.q[ids],self.y[ids]
        f = np.concatenate((q[:,None],path(ms,q)[0]),1)
        end = y
        costs = np.full(len(ids),np.inf)
        cuts = np.full(len(ids),-1)
        rev = [end]
        d = q.shape[1]//2
        for j in reversed(range(len(ms))):
            diff = end-f[:,j+1]
            same = ~diff.any(1)
            src,delta = (f[:,j,d:],diff[:,:d]) if j%2 else (f[:,j,:d],diff[:,d:])
            raw = np.einsum('bi,bij->bj',src,ms[j])
            toward = np.sum((raw-np.rint(raw))*delta,1)
            legal = (np.abs(diff).sum(1)==1)&(toward>=.375)
            price = np.where(same,-1.,np.where(legal,.5-toward,np.inf))
            best = price<=costs
            costs[best],cuts[best] = price[best],j
            end = end-step(end,j,ms[j])
            rev.append(end)
        b = np.stack(rev[::-1],1)
        ix = np.flatnonzero(np.isfinite(costs))
        result = [None]*len(ids)
        if len(ix):
            states = np.stack([np.vstack((f[i,:cuts[i]+1],b[i,cuts[i]+1:])) for i in ix])
            batches = split(*calculus.evidence(self.c,tuple(t[ix] for t in h),states))
            for i,state,datum in zip(ix,states,batches,strict=True):
                result[i] = digest(state),int(costs[i]==-1),datum
        return result

    def branch(self,mode,logs,programs):
        old,visits = self.start.copy(),np.zeros(1024,int)
        p,value = self.first,self.value
        archive = [self.zero]+([p] if self.accepted else [])
        details = []
        assert len(logs)==(0 if not self.accepted else 1 if mode=='full' or not logs[0]['accepted'] else 2)
        for wave,rec in enumerate(logs,1):
            x = summaries(old,self.empty,visits,p)
            assert digest(x)==rec['features']
            ids = rank(mode,x,programs,wave,self.seed)
            assert ids==rec['read'] and len(set(ids))==len(ids)
            if mode=='learn' and wave==2:
                assert rank('twice',x,programs,wave,self.seed)==rec['first_only']
                # Read-only post-score check of the effective decision boundary.
                for name in ('first','second'):
                    v = tree(programs[name],x)
                    cutoff = np.sort(v)[512]
                    tied = np.flatnonzero(v==cutoff)
                    taken = 512-int((v>cutoff).sum())
                    self.boundary[name] = [float(cutoff),len(tied),taken,
                                           int((v>0).sum()),int((v[tied]==0).sum())]
                    if self.seed==243099:
                        self.boundary[name].extend([float(v[793]),float(x[793,25])])
            prior = handles(old)
            trial = old.copy()
            proposed = self.read(parent.change(self.c,p,self.radius),ids)
            assert handles(proposed)==rec['proposed']
            for i,v in zip(ids,proposed,strict=True):
                if mode!='withhold' or trial[i] is None:
                    trial[i] = v
            now = handles(trial)
            assert fingerprint(now)==rec['ledger']
            correct = [i for i in ids if prior[i]!=self.truth[i] and now[i]==self.truth[i]]
            details.append(dict(gained=correct,fixed=[i for i in correct if prior[i] is not None],
                lost=[i for i in ids if prior[i]==self.truth[i] and now[i]!=self.truth[i]],
                wrong=sum(v is not None and v!=t for v,t in zip(now,self.truth,strict=True)),
                novel=sorted(set(correct)-set(rec.get('first_only',ids)))))
            test,best = self.validate(rec,10*(ARMS.index(mode)+1)+wave,value,trial)
            if rec['accepted']:
                p,value,old = test,best,trial
                visits[ids] += 1
                archive.append(p)
        self.committed[mode] = old
        return archive,details


def truth(a,h,q):
    seq = path(parts(a,tuple(t[:1024] for t in h)),q[:1024])[0]
    return [digest(x) for x in np.concatenate([q[:1024,None],seq],1)]


def practice(disk):
    summary = read('training')
    raw = disk.get_slot('recoup','training')
    assert sha256(raw).hexdigest()==summary.pop('seal')
    assert json.loads(raw)==dict(training=fingerprint(summary))
    programs,roots = {},{}
    for name,v in summary['frames'].items():
        values = decode(disk,'program'+name,v,v['key'])
        assert 0<=values.min() and values.max()<2**32
        program = values.astype('<u4').tobytes()
        assert len(program)==512 and sha256(program).hexdigest()==v['body']
        programs[name] = program
        j,cut = np.frombuffer(program,'<f4')[:2]
        roots[name] = ['leaf' if j<0 else summary['features'][int(j)],float(cut)]
    assert len(programs)==4 and len(summary['replicas'])==8
    banks = [{v['seed']:v for v in bank} for bank in summary['banks']]
    assert summary['rereads']==sum(len(b) for b in banks)*1024<=16384
    bases = {r['seed']:r for r in retired.read('records')['rows'][:4]}
    observed = [set(),set()]
    counts = [[0]*5 for _ in range(2)]
    for v in summary['replicas']:
        seed = v['seed']
        base,g = v['base'],v['replica']
        assert seed==3000000+10*base+g
        c = retired.model(bases[base],'deployed')
        radius,_ = parent.fields(c,c)
        p = np.random.default_rng(10000000+base+g).integers(-32767,32768,len(radius)).astype('<i2')
        a = parent.change(c,p,radius)
        h,w = sample(dict(seed=seed,n=1280,steps=9,width=6,limit=2097152))
        q = run(c,h,run(a,h,w,False),True)
        y = run(a,h,q,False)
        real = truth(a,h,q)
        assert digest(q)==v['proposal'] and digest(y)==v['reply'] and fingerprint(real)==v['truth']
        check = Audit(disk,c,h,q,y,real,seed,v['initial'])
        if not check.accepted:
            continue
        slots,packet = check.start.copy(),check.first
        seen = np.zeros(1024,int)
        for j in range(2):
            observed[j].add(seed)
            rec = banks[j][seed]
            x = summaries(slots,check.empty,seen,packet)
            assert digest(x)==rec['features']
            after = check.read(parent.change(c,packet,radius),FIT)
            assert fingerprint(handles(after))==rec['reads']
            def price(i,s):
                return 1 if s is None else 0 if s[0]==real[i] else 2
            rewards = [price(i,slots[i])-price(i,after[i]) for i in FIT]
            assert rewards==rec['reward']
            for reward in rewards:
                counts[j][reward+2] += 1
            if j==0:
                sel = rank('learn',x,programs,1,seed)
                r = v['experiment']
                assert r['read']==sel and r['proposed']==handles([after[i] for i in sel])
                for i in sel:
                    slots[i] = after[i]
                assert fingerprint(handles(slots))==r['ledger']
                packet,_ = check.validate(r,11,check.value,slots)
                if not r['accepted']:
                    break
                seen[sel] += 1
    assert observed==[set(b) for b in banks]
    print('Practice',counts,roots,flush=True)
    return programs,dict(roots=roots,outcomes=counts)


def verify(r,disk,programs):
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
    assert schedule['history']==fingerprint([r['initial'],logs])
    assert schedule['log']==[digest(q),digest(y),digest(torch.stack(h)[:,:1280].numpy()),
                              {k:digest(t.numpy()) for k,t in c.state_dict().items()}]
    real = truth(a,h,q)
    assert fingerprint(real)==score['truth']
    check = Audit(disk,c,h,q,y,real,seed,r['initial'])
    assert sum(s is not None and s[0]!=v for s,v in zip(check.start,real,strict=True))==score['initial_wrong']
    final = dict(first=check.first)
    for mode in ARMS:
        archive,detail = check.branch(mode,logs[mode],programs)
        assert detail==score['histories'][mode]
        final[mode] = archive[-1]
        if mode=='learn':
            final['rollback'] = archive[max(0,len(archive)-2)]
    assert {k:digest(p) for k,p in final.items()}==schedule['programs']
    terminal = slot(f'wave{seed}_1',2)
    wins = {}
    for k,p in final.items():
        call(k,terminal,parent.change(c,p,radius),np.arange(1280,2304))
        wins[k] = set(r['calls'][k]['wins'])
        assert len(wins[k])==score['total'][k]
    arm = wins['learn']
    assert score['pairs']=={k:[len(arm-w),len(w-arm)] for k,w in wins.items()}
    unique = arm-wins['twice']-wins['withhold']-wins['rollback']
    reverse = wins['twice']&wins['withhold']&wins['rollback']-arm
    assert sorted(unique)==score['unique'] and sorted(reverse)==score['reverse']
    his = score['histories']['learn']
    approved = sum(v['accepted'] for v in logs['learn'])
    chain = bool(approved==2 and his[0]['fixed'] and his[1]['novel'] and unique)
    assert chain==score['dependent']
    a1,b1 = check.committed['learn'],check.committed['twice']
    changed = [i for i,(j,k) in enumerate(zip(handles(a1),handles(b1),strict=True)) if j!=k]
    def signature(x):
        return None if x is None else tuple(digest(z) for z in x[2])
    changed_inputs = [i for i,(j,k) in enumerate(zip(a1,b1,strict=True)) if signature(j)!=signature(k)]
    if seed==243099:
        assert changed==[793] and 793 in his[1]['fixed'] and 793 in his[1]['novel']
    else:
        assert not changed
    print('boundary',seed,check.boundary,'changed inputs',len(changed_inputs),changed_inputs[:5],flush=True)
    first = logs['learn'][0]['read'] if logs['learn'] else []
    second = logs['learn'][1]['read'] if len(logs['learn'])>1 else []
    overlap = len(set(first)&set(second))
    # A training path can be corrected without any particular held-out decision
    # depending on that path. Retain those two facts separately.
    print(seed,chain,len(unique),len(reverse),overlap,flush=True)
    return dict(seed=seed,dependent=chain,overlap=overlap,unique=sorted(unique),
                reverse=sorted(reverse),accepted=approved,
                changes=len(set(second)-set(logs['learn'][1]['first_only'])) if second else 0)


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('record','verify')
    rec,gate,ledger = (read(k) for k in ('records','gate','ledger'))
    assert rec['archive']==sha256(FILE.read_bytes()).hexdigest()
    assert rec['dispatch']==[r['seed'] for r in rec['rows']]==list(range(243099,251099,1000))
    assert ledger['arms']==[*ARMS,'first','rollback']
    disk,_ = HoloDriveV5.mount(FILE,master_nonce=NONCE,full_audit=True)
    try:
        programs,development = practice(disk)
        outputs = [verify(r,disk,programs) for r in rec['rows']]
    finally:
        disk.close()
    for key,p in rec['panels'].items():
        first = int(key.split('-')[-1])
        rows = [r for r in rec['rows'] if first<=r['seed']<first+4000]
        assert len(rows)==4
        assert p['physical']==sum(len(c['ids']) for r in rows for c in r['calls'].values())==54272
        for r in rows:
            for k,v in r['logs'].items():
                assert sum(len(t['read']) for t in v)<=(2048 if k=='unlimited' else 1024)
        t,g = p['total'],gate['rows'][key]
        assert all(sum(r['score']['total'][k] for r in rows)==v for k,v in t.items())
        assert g['candidate']['value']==t['learn']
        assert g['baseline']['value']==max(v for k,v in t.items() if k not in ('learn','unlimited'))
        assert g['signal']==max(0,t['learn']-max(t[k] for k in ('twice','shuffle','rotate','withhold','rollback')))
        assert sum(r['score']['dependent'] for r in rows)==p['dependent']
        assert g['valid']==(p['dependent']>=2 and t['learn']>=t['unlimited'])
    raw = compact(dict(training=development,rows=outputs))+b'\n'
    dest = HOME/'reopen_audit.json'
    if mode=='record':
        with dest.open('xb') as f:
            f.write(raw)
    assert dest.read_bytes()==raw
    print('Self-generated teachers, selections, edits, exact returns, rewinds and gate verified.')


if __name__=='__main__':
    main(sys.argv[1])
