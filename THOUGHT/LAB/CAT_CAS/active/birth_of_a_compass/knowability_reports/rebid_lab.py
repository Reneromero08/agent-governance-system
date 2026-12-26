"""One budget across initial attempts, newly scheduled experiments and reopened failures.

FRAME: readout
OFF-FRAME: reallocate paid returns after a reversible sender update
CARRIER: catalytic_tape
REPRO: bash rebid.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use a reply archive to invent and transfer a choice of experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline development and fresh native CPU weight corrections, no installed changes
"""
import numpy as np
import torch

import rebid as alg
import weft as wt
from weft_lab import SEED,POOL,prev,old,HERE,LAB,bank,previous,tape,cap,sha,check,encode,move

FILE = HERE/'rebid.holo'
NONCE = b'compass-097-demo'
MANIFEST = [
    *((k,'transfer','ordinary',4,12,1536,2**21) for k in (227097,228097)),
    *((k,'transfer','ordinary',4,12,3072,2**21) for k in (229097,230097)),
    *((k,'transfer','analytic',5,8,1536,2**19) for k in (231097,232097)),
    *((k,'transfer','analytic',5,8,3072,2**19) for k in (233097,234097))
]


class Budget:
    def __init__(self,plan):
        self.plan = plan
        self.dispatch = []
        self.sealed = False
        self.validate(MANIFEST)
        check(len(alg.ALL)==len(set(alg.ALL))==12,'arms')
        check(plan['holdouts']==['ordinary-short-227097','ordinary-long-229097',
                'odd-short-231097','odd-long-233097'],'panels')
        check([plan['caps'][k] for k in ('live forward rows','retired replay rows',
            'fit passes per policy','new weight fits per sender','policy bytes',
            'wall seconds','peak RSS MiB')]==[6144,14336,5,4,2048,1800,4096]
            and plan['trial_limit']==1,'cost limits')

    @staticmethod
    def validate(rows):
        check(len(rows)==8,'size')
        for i,r in enumerate(rows,227):
            mode,d,t,l = ('ordinary',4,12,21) if i<231 else ('analytic',5,8,19)
            check(r==(i*1000+97,'transfer',mode,d,t,1536 if i in (227,228,231,232) else 3072,2**l),
                  'identifier, role or shape')

    def draw(self,row):
        check(self.sealed,'unsealed policy')
        if self.dispatch:
            self.complete()
        i = len(self.dispatch)
        check(i<8 and row==MANIFEST[i],'capture order')
        self.dispatch.append(row[0])
        self.n = row[5]
        self.calls = {}

    def ask(self,seed,k,ids):
        check(self.dispatch[-1]==seed and k not in self.calls,'identity')
        i = len(self.calls)
        check(i<14 and ('start','second',*alg.ALL)[i]==k,'stage')
        size = 512 if i==0 else 256 if i==1 else self.n-768
        check(ids.shape==(size,) and ids.dtype.kind=='i' and len(np.unique(ids))==size
              and ids.min()>=0 and ids.max()<self.n,'dispatch')
        if i==0:
            check(np.array_equal(ids,SEED),'initial')
        if i==1:
            check(np.isin(ids,POOL).all(),'early')
        self.calls[k] = size

    def complete(self):
        check(list(self.calls)==['start','second',*alg.ALL] and all(self.calls[k]+768==self.n
              for k in alg.ALL),'budget mismatch')


def transport(store,seed,k,p):
    a,b = [old.channel.make_j_frame(seed+10*k+i) for i in (1,2)]
    mat = np.zeros(((len(p)+31)//32,32))
    mat.flat[:len(p)] = p
    wire = old.channel.cap_j_vector(torch.from_numpy(mat@a)).numpy().astype('<f8').tobytes()
    payload,loan = move(wire)
    raw = store.slot(f'edit{seed}_{k}',payload)
    x = np.frombuffer(raw,'<f8').reshape(-1,32)@(a.T@b)@b.T
    check(np.max(np.abs(mat-x))<.125 and len(raw)==len(mat)*256,'weight transfer')
    return np.rint(x.ravel()[:len(p)]).astype('<i2'),dict(wire=sha(raw),frames=len(mat),loan=loan)


def commit_wave(store,seed,k,groups):
    data = {name:dict(ids=ids.tolist(),proposal=tape.fingerprint(q)) for name,(ids,q) in groups.items()}
    return sha(store.slot(f'wave{seed}_{k}',encode(data)))


def submit(j,budget,k,ids,q):
    budget.ask(j.seed,k,ids)
    check(q.shape==(len(ids),2*j.c.d_half) and q.abs().max()<2**29,'shape')
    rec,wire = old.exchange(q,j.seed)
    y = tape.native(j.a,wt.subset(j.u,ids),rec)
    ok = alg.equal(y,j.x[ids])
    check(np.array_equal(ok,alg.equal(q,j.w[ids])),'false admission')
    j.receipts[k] = dict(ids=ids.tolist(),proposal=tape.fingerprint(q),wire=wire,
                         reply=tape.fingerprint(y),wins=ids[ok].tolist())
    return y,ok


def opening(j,budget,store):
    c = j.c
    zero = wt.zero(c)
    check(bank.fingerprints(wt.model(c,zero))==bank.fingerprints(c),'zero update')
    h0 = wt.subset(j.u,SEED)
    q0 = cap.restore(c,h0,j.x[SEED])
    seal0 = commit_wave(store,j.seed,0,dict(start=(SEED,q0)))
    y0,ok0 = submit(j,budget,'start',SEED,q0)
    data = wt.sites(c,h0,q0,y0)
    p1,learn1 = wt.update('adaptive',c,zero,[],data,h0,q0,y0)
    p1,f1 = transport(store,j.seed,1,p1)
    first = wt.model(c,p1)
    pool_h = wt.subset(j.u,POOL)
    base = cap.restore(c,pool_h,j.x[POOL])
    idx = POOL[wt.rank(wt.sites(c,pool_h,base),p1,'blind')]
    h1 = wt.subset(j.u,idx)
    q1 = cap.restore(first,h1,j.x[idx])
    seal1 = commit_wave(store,j.seed,1,dict(second=(idx,q1)))
    y1,ok1 = submit(j,budget,'second',idx,q1)
    obs = wt.sites(c,h1,q1,y1)
    p2,learn2 = wt.update('adaptive',c,p1,[data.data(512)],obs,h1,q1,y1)
    p2,f2 = transport(store,j.seed,2,p2)
    check(learn1['fits']+learn2['fits']<=4,'fit cap')
    j.record.update(frames=[f1,f2],updates=[learn1,learn2],seals=[seal0,seal1])
    return [c,first,wt.model(c,p2)],[(SEED,q0,y0,ok0),(idx,q1,y1,ok1)]


def allocate(programs,models,u,x,paid,prior):
    role = np.full(len(x),-1)
    solved = np.zeros(len(x),dtype=bool)
    signed = torch.zeros_like(x)
    offered = np.zeros_like(solved)
    for k,(ids,guess,answer,ok) in enumerate(paid):
        role[ids] = k
        solved[ids] = ok
        misses = ids[~ok]
        if len(misses):
            view = old.alg.Views(models[k],wt.subset(u,misses),x[misses],answer[~ok],prior)
            check(torch.equal(view.guess,guess[~ok]),'old model')
            s = old.fixed(view,x[misses],answer[~ok])[0]['signed']
            signed[misses] = s
            offered[misses] = ~alg.equal(s,guess[~ok])
    q,features,analytic,same = alg.table(models,u,x,role)
    for k,(ids,guess,_,_) in enumerate(paid):
        check(torch.equal(q[k][ids],guess),'opening changed')
    eligible = ~(solved|same)
    selected = alg.choose(programs,features,analytic,eligible,role,offered)
    check(np.sum(role[selected['expand']]>=0)==np.sum(role[selected['rotate']]>=0),
          'unequal rotation')
    choices = {}
    for name,ids in selected.items():
        new = q[1 if name=='rollback' else 2][ids].clone()
        if name=='signed':
            retry = role[ids]>=0
            new[retry] = signed[ids[retry]]
        check(not solved[ids].any(),'duplicate admission')
        if name!='rollback':
            for k in (0,1):
                at = role[ids]==k
                check(not alg.equal(new[at],q[k][ids[at]]).any(),'repeated failure')
        choices[name] = (ids,new)
    witnesses = dict(open_fail=int(((role>=0)&~solved).sum()),eligible=int((eligible&(role>=0)).sum()),
                     feature_sha=sha(features.tobytes()),signed=int(offered.sum()))
    return choices,witnesses


def summarize(calls,updates):
    opened = set(calls['start']['ids']+calls['second']['ids'])
    first = set(calls['start']['wins']+calls['second']['wins'])
    earned = {k:set(calls[k]['wins']) for k in alg.ALL}
    total = {k:len(v|first) for k,v in earned.items()}
    retries = {k:len(opened.intersection(calls[k]['ids'])) for k in alg.ALL}
    recovered = {k:len(opened&v) for k,v in earned.items()}
    displaced = {k:len(earned['unopened']-set(calls[k]['ids'])) for k in alg.ALL}
    check(all(total[k]-total['unopened']==recovered[k]-displaced[k] for k in alg.ALL
              if k!='rollback'),'return accounting')
    extra = opened&(earned['expand']-earned['linear']-earned['success'])
    reverse = opened&(earned['linear']-earned['expand']-earned['success'])
    return dict(initial=len(first),totals=total,retries=retries,recovered=recovered,displaced=displaced,
                dependent=sorted(extra) if all(d['accepted'] for d in updates) else [],
                reverse=sorted(reverse) if all(d['accepted'] for d in updates) else [])


@torch.no_grad()
def case(row,store,budget,programs,prior):
    j = prev.Judge(row,store,budget)
    models,paid = opening(j,budget,store)
    choices,info = allocate(programs,models,j.u,j.x,paid,prior)
    j.record['seals'].append(commit_wave(store,j.seed,2,choices))
    for k,(ids,q) in choices.items():
        submit(j,budget,k,ids,q)
    check(len(j.receipts)==2+len(alg.ALL),'missing stage')
    j.record.update(diagnostics=info,score=summarize(j.receipts,j.record['updates']))
    return j.record


def panel(cases):
    stats = {key:{k:sum(r['score'][key][k] for r in cases) for k in alg.ALL}
             for key in ('totals','retries','recovered','displaced')}
    s = stats['totals']
    dep,rev = [sum(len(r['score'][k]) for r in cases) for k in ('dependent','reverse')]
    best = max(alg.ALL[1:],key=s.get)
    signal = max(0,s['expand']-max(s[k] for k in alg.CAUSAL))
    valid = s['expand']-s['unopened']>=4 and s['expand']-s['rollback']>=2 and dep>=2
    n = sum(r['n'] for r in cases)
    return dict(**stats,dependent=dep,reverse=rev,best=best,signal=signal,valid=valid,live=n,
                physical=1536+len(alg.ALL)*(n-1536),query_bytes=256*n,
                reply_bytes=16*cases[0]['width']*n,
                weight_bytes=sum(256*f['frames'] for r in cases for f in r['frames']))
