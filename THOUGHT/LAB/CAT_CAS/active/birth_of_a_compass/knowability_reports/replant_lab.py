"""Practice behind a simulated sender, then seal the program before native transfer.

FRAME: readout
OFF-FRAME: recover interrupted native loans after two rejected forward challenges
CARRIER: catalytic_tape
REPRO: bash replant.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use counterfactual failures to expand the set of executable repairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU replay, forward service, bounded integer grammar, no hardware claim
"""
import numpy as np
import torch

import backcast_lab as old
import replant as alg
from backcast_lab import HERE,LAB,previous,bank,check,sha,encode,cap,tape

FILE = HERE/'replant.holo'
NONCE = b'compass-094-demo'
PARENT = '5ffe6c4eba2bfeb126ed8e0f4b2daf956121b26b9a11fbdda22f8c52b572e41e'
MANIFEST = [
    *((s,'learn','ordinary',4,12,512,2097152) for s in (193094,194094,195094,196094)),
    *((s,'select','ordinary',4,12,512,2097152) for s in (197094,198094,199094,200094)),
    *((s,'transfer','euler',7,10,1024,1048576) for s in (201094,202094,203094,204094)),
    *((s,'transfer','analytic',6,6,1024,524288) for s in (205094,206094,207094,208094))
]


class Budget:
    def __init__(self,plan):
        self.plan = plan
        self.receipts = {}
        self.validate(MANIFEST)
        check((alg.K,alg.LIMIT,len(alg.ALL),len(set(alg.ALL)))==(12,4,14,14),'language caps')
        check(plan['holdouts']==['euler-replant-201094','analytic-replant-205094'],'panels')
        check([plan['caps'][k] for k in ('simulated practice tapes','target tapes','siblings per task',
            'live forward rows','policy bytes','new operations')]==[4096,4096,12,12288,256,4]
              and plan['trial_limit']==1,'wrong caps')

    @staticmethod
    def validate(rows):
        check(len(rows)==16,'wrong count')
        for i,row in enumerate(rows,193):
            phase = ('learn','select','transfer','transfer')[(i-193)//4]
            shape = (('ordinary',4,12,512,2**21) if i<201 else
                     ('euler',7,10,1024,2**20) if i<205 else ('analytic',6,6,1024,2**19))
            check(row==(1000*i+94,phase,*shape),'invalid manifest')

    def draw(self,row):
        i = len(self.receipts)
        check(i<16 and MANIFEST[i]==row and row[0] not in self.receipts,'capture dispatch')
        if i:
            self.complete()
        self.row = row
        self.out = dict(siblings=[],calls={})
        self.receipts[row[0]] = self.out
        self.indices = {'start':np.arange(row[5])}

    def sibling(self,seed,k):
        check(seed==self.row[0] and k==len(self.out['siblings'])+1 and k<=alg.K,'sibling dispatch')
        self.out['siblings'].append(k)

    def ask(self,seed,name,ids):
        check(seed==self.row[0] and name not in self.out['calls'],'duplicate query')
        check(name in ('start','signed') or (self.row[1]=='transfer' and name in alg.ALL
              and len(self.out['siblings'])==alg.K),'arm')
        key = 'third' if name in alg.ALL else name
        check(key in self.indices and np.array_equal(ids,self.indices[key]),'question dispatch')
        self.out['calls'][name] = len(ids)

    def complete(self):
        expected = {'start','signed'}
        if self.row[1]=='transfer':
            expected.update(alg.ALL)
        check(set(self.out['calls'])==expected and len(self.out['siblings'])==12,'unfinished batch')


def canonical(b,mode,d):
    c = bank.make_block(mode,d)
    for p,q in zip(c.parameters(),b.parameters(),strict=True):
        p.copy_(q)
    check(cap.same_wire(c,b),'canonical projection')
    return c


def sibling(c,b,seed,k):
    rng = np.random.default_rng(10000000+100*seed+k)
    r = cap.radius(c)
    model = cap.move(c,r*rng.uniform(-1.,1.,len(r)))
    check(cap.same_wire(model,b),'wrong projection')
    return model


def practice(seed):
    parent,g = (181093,2) if seed<197094 else (182093,4)
    vault = bank.CatOSHoloV5Vault(old.FILE,'block'+str(parent),old.NONCE)
    b = bank.make_block('ordinary',4)
    vault.cold_mount_into(b,generation=g)
    c = canonical(b,'ordinary',4)
    a = sibling(c,b,seed,0)
    return a,b,dict(parent=parent,deployed=g,source=bank.fingerprints(a),recipient=bank.fingerprints(b))


class Judge(old.Judge):
    def __init__(self,row,store,budget):
        budget.draw(row)
        self.budget = budget
        seed,role,mode,d,t,n,limit = row
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.u = tuple(torch.from_numpy(rng.standard_normal((n,t,3))*3.).unbind(1))
        self.w = torch.from_numpy(rng.integers(-limit,limit+1,(n,2*d))).double()/65536
        self.a,self.b,meta = (practice(seed) if role!='transfer' else
                              store.capture(seed,mode,d,(self.w,self.u)))
        self.c = canonical(self.b,mode,d)
        self.x = tape.native(self.a,self.u,self.w)
        check(torch.equal(cap.restore(self.a,self.u,self.x),self.w),'rollback')
        edited = self.w.clone()
        edited[:,0] += 1./65536
        check(not old.match(tape.native(self.a,self.u,edited),self.x).any(),'bad acceptance')
        self.receipts = {}
        self.record = dict(seed=seed,role=role,family=mode,width=d,steps=t,n=n,limit=limit,
                           bank=meta,endpoint=tape.fingerprint(self.x),origin=tape.fingerprint(self.w),
                           calls=self.receipts)


def alternative(view):
    # The nearest scaled boundary can belong to a different scalar than the first failure.
    z,q,n,_,_,weight = view.data
    margin = (.5-np.abs(z-q))/np.maximum(n*weight,1.e-12)
    cut,col = np.divmod(margin.reshape(view.n,-1).argmin(1),margin.shape[2])
    delta = z[view.row,cut,col]-q[view.row,cut,col]
    state = view.p[view.row,cut].copy()
    coord = (1-cut%2)*margin.shape[2]+col
    state[view.row,coord] -= np.where(delta>=0,1,-1)
    x = list((torch.from_numpy(state).double()/65536).chunk(2,dim=1))
    for j in reversed(range(view.l)):
        active = x[j%2]
        amt = torch.bmm(active.unsqueeze(1),view.ops[j]).squeeze(1)
        x[1-j%2] = x[1-j%2]-torch.where(torch.from_numpy(cut>=j)[:,None],torch.round(amt*65536)/65536,0.)
    return torch.cat(x,dim=1)


def registers(seed,c,b,idx,h,x,z,y,r,v,prior,budget):
    view = old.alg.Views(c,h,x,v,prior)
    check(torch.equal(view.guess,z),'canonical replay')
    repeat = old.fixed(view,x,v)[0]['signed']
    branch = alternative(view)
    common = [tape.tape(t) for t in (z,r,cap.restore(c,h,y),view.next,branch)]
    models = []
    for k in range(1,alg.K+1):
        budget.sibling(seed,k)
        model = sibling(c,b,seed,k)
        inv = [tape.tape(cap.restore(model,h,target)) for target in (x,y,v)]
        models.append(np.stack([*common[:4],*inv,common[-1]],axis=1))
    regs = np.stack(models,axis=2)
    check(regs.shape==(len(idx),8,12,z.shape[1]) and np.abs(regs).max()<2**45,'register contract')
    return regs,tape.tape(repeat)


def prefix(row,store,prior,budget):
    judge = Judge(row,store,budget)
    seed,_,_,_,_,n,_ = row
    z = cap.restore(judge.c,judge.u,judge.x)
    y,ok = judge.challenge(('start',),np.arange(n),z)
    first = np.flatnonzero(~ok)
    budget.indices['signed'] = first
    check(len(first)>0,'no first errors')
    h = tuple(t[first] for t in judge.u)
    view = old.alg.Views(judge.c,h,judge.x[first],y[first],prior)
    r = old.fixed(view,judge.x[first],y[first])[0]['signed']
    v,solved = judge.challenge(('signed',),first,r)
    sub = np.flatnonzero(~solved)
    idx = first[sub]
    budget.indices['third'] = idx
    check(len(idx)>0,'no unresolved rows')
    h = tuple(t[idx] for t in judge.u)
    raw,repeat = registers(seed,judge.c,judge.b,idx,h,judge.x[idx],z[idx],y[idx],
                           r[sub],v[sub],prior,budget)
    judge.record.update(first_misses=first.tolist(),unresolved=idx.tolist(),
                        register_sha=sha(raw.astype('<i8').tobytes()))
    return judge,idx,raw,repeat


def propose(raw,repeat,readers):
    proposals = alg.analytic(raw,repeat)
    indices = {}
    for name in alg.LEARN:
        reader = readers['primitive' if name=='primitive' else 'learned']
        guess,chosen = reader.choose(raw,name)
        proposals[name] = guess
        indices[name] = chosen.tolist()
    return proposals,indices


def score(judge,idx,raw,repeat,readers):
    proposals,indices = propose(raw,repeat,readers)
    counts = {}
    for name in alg.ALL:
        guess = torch.from_numpy(proposals[name]).double()/65536.
        _,ok = judge.challenge((name,),idx,guess)
        counts[name] = int(ok.sum())
    # Only the judge opens these labels, after all questions have been chosen.
    truth = tape.tape(judge.w[idx])
    full = alg.apply(raw,readers['learned'].ops)
    covered = alg.reach(full,truth)
    earliest = np.where(covered.any(1),covered.argmax(1),-1)
    novel = earliest>=alg.BASE
    learned = (proposals['learned']==truth).all(1)
    direct = np.stack([proposals[k] for k in alg.FIXED],axis=1)
    beyond = learned&novel&~(direct==truth[:,None,:]).all(2).any(1)
    from_model = covered[:,4]
    judge.record.update(repairs=counts,choices=indices,first_register=earliest.tolist(),
             newly_covered=int(novel.sum()),novel_hits=int((novel&learned).sum()),
             outside_fixed=int(beyond.sum()),outside_models=int((learned&~from_model).sum()))
    return judge.record
