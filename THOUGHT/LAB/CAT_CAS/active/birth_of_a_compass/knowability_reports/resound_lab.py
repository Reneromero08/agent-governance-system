"""Charge rehearsal and reference calls and keep all score inputs behind the decision seal.

FRAME: readout
OFF-FRAME: match native forward predictions after a CatOS precision change
CARRIER: catalytic_tape
REPRO: bash resound.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn how to generate new calibration tapes from deployment errors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical V4 software fidelity study, widened calibration range, no installed changes
"""
import numpy as np
import torch
import resound as alg
import rebid_lessons as wire
import audit_retrace as retired
import retrace as rt
from retrace_lab import prev,bank,previous,wt,cap,tape,sha,encode,check,HERE,LAB
from _lib.evidence.compass import move

FILE = HERE/'resound.holo'
NONCE = b'compass-100-demo'
MANIFEST = [
    *((s,'transfer','ordinary',4,12,1216,2**21) for s in (251100,252100,253100,254100)),
    *((s,'transfer','analytic',5,8,1216,2**19) for s in (255100,256100,257100,258100))
]
PARENT = {'retrace.holo':'5a0216ed1526e69e440f62ff928477eb860447ac594f46fbbe54fbd90f76b1fa',
          'retrace_records.json':'0ffe2f141b5938622e5518db1895edbeaee30be6e1b872fbd33e2b1b99801b9a'}
FRESH = np.arange(192,1216)


class Budget:
    def __init__(self,plan):
        self.plan,self.dispatch,self.ready = plan,[],False
        self.validate(MANIFEST)
        self.rehearsal = 0
        check(len(alg.ALL)==len(set(alg.ALL))==15,'arms')
        check(plan['holdouts']==['ordinary-resound-251100','odd-resound-255100'],'panels')
        check([plan['caps'][k] for k in ('fresh jobs','calibration rows','peak probe ticks',
            'edits per sender','frames per edit','law bytes','practice probes',
            'wall seconds','peak RSS MiB')]==[4096,896,alg.R,2,16,1024,2048,1800,4096]
            and plan['trial_limit']==1,'limits')

    @staticmethod
    def validate(rows):
        check(len(rows)==8,'size')
        for i,r in enumerate(rows,251):
            m,d,t,l = ('ordinary',4,12,21) if i<255 else ('analytic',5,8,19)
            check(r==(i*1000+100,'transfer',m,d,t,1216,2**l),'capture manifest')

    def draw(self,row):
        check(self.ready,'unsealed laws')
        if self.dispatch:
            self.complete()
        i = len(self.dispatch)
        check(i<8 and row==MANIFEST[i],'capture order')
        self.dispatch.append(row[0])
        self.width,self.calls,self.done = row[3]*2,{},[]

    def ask(self,seed,k,ids,q):
        check(seed==self.dispatch[-1] and len(self.done)<len(alg.SEARCH)
              and k==alg.SEARCH[len(self.done)],'arm')
        prior = self.calls.get(k,[])
        check(len(prior)<32 and ids.shape==(16,) and ids.dtype.kind=='i' and ids.min()>=0
              and ids.max()<64 and len(set(ids))==16 and not set(ids).intersection(prior),'contexts')
        check(q.shape==(16,self.width) and q.dtype.kind=='i' and q.min()>=-alg.R
              and q.max()<=alg.R,'question range')
        self.calls[k] = prior+ids.tolist()

    def finish(self,k,n):
        check(alg.SEARCH[len(self.done)]==k and len(self.calls.get(k,[]))==16*n,'missing call')
        self.done.append(k)

    def complete(self):
        check(tuple(self.done)==alg.SEARCH,'incomplete trial')


def packed(p):
    # Two signed 16-bit cells fit losslessly in one CAT_CHAT scalar.
    check(p.dtype==np.dtype('<i2') and len(p)<=1024 and np.min(p)>=-32767,'weight range')
    raw = p.tobytes()
    return np.frombuffer(raw.ljust(((len(raw)+127)//128)*128,b'\0'),'<u4').reshape(-1,32)


def send(store,seed):
    seen = set()
    def transfer(kind,wave,p):
        code = ('start',*alg.SEARCH).index(kind)*10+wave
        check(code not in seen and wave in (0,1,2),'duplicate trial')
        seen.add(code)
        key = seed+10*code+1
        a,b = [bank.channel.make_j_frame(key+i) for i in (0,1)]
        data = packed(p)
        buf = bank.channel.cap_j_vector(torch.from_numpy(data.astype(float)@a)).numpy().astype('<f8').tobytes()
        body,loan = move(buf)
        raw = store.slot(f'edit{seed}_{code}',body)
        v = np.frombuffer(raw,'<f8').reshape(-1,32)@(a.T@b)@b.T
        check(len(data)<=16 and len(raw)==256*len(data) and abs(v-data).max()<.125,'wire')
        out = np.rint(v).astype('<u4').view('<i2').ravel()[:len(p)]
        return out,dict(code=code,wire=sha(raw),loan=loan,frames=len(data))
    return transfer



def certify(a,h,w):
    states = tape.trajectory(a,h,w)
    check(max(float(z.abs().max()) for z in states)*65536<2**45,'tick range')
    return states[-1]


def measure(model,u,w,y):
    return int((tape.native(model,u,w)==y).all(1).sum())


def validation(u,w,x):
    h,q,y = wt.subset(u,alg.VAL),w[alg.VAL],x[alg.VAL]
    return lambda m:measure(m,h,q,y)


def session(c,u,w,x,seed,limit,validate):
    return alg.Design(c,wt.subset(u,alg.FIT),w[alg.FIT],x[alg.FIT],seed,limit,validate)


def setup(r):
    c = retired.model(r,'deployed')
    a = rt.view(c,wt.zero(c),'sample',r['seed'],1)
    seed = 5000000+r['seed']
    rng = np.random.default_rng(seed)
    u = tuple(torch.from_numpy(rng.standard_normal((448,9,3))*3.).unbind(1))
    w = torch.from_numpy(rng.integers(-2097152,2097153,(448,12))).double()/65536
    x = certify(a,u,w)
    validate = validation(u,w,x)
    design = session(c,u,w,x,seed,2**21,validate)
    assess = lambda m:measure(m,tuple(t[192:] for t in u),w[192:],x[192:])
    return design,a,validate,assess,design.start,design.initial


def simulate(active,expr,budget):
    trials,following = [],[]
    for design,a,validate,assess,state,fields in active:
        ids,q = design.ask(state,'learn',expr,fields)
        check(len(set(ids))==16 and not set(ids).intersection(state.ids)
              and np.max(abs(q))<=alg.R,'practice input')
        budget.rehearsal += len(ids)
        check(budget.rehearsal<=2048,'practice cap')
        predicted = design.predict(state,ids,q)
        y = certify(a,wt.subset(design.u,ids),torch.from_numpy(q).double()/65536.)
        g,v,p = design.fit(state,ids,q,y)
        updated,value = design.advance(state,ids,g,v,p,validate)
        trials.append(dict(seed=design.seed,ids=ids.tolist(),tapes=sha(q.astype('<i8').tobytes()),
            prediction=tape.fingerprint(predicted),response=tape.fingerprint(y),packet=sha(p.tobytes()),
            previous=state.value,quality=value,score=assess(wt.model(design.c,updated.p))))
        if updated is not state and value<128:
            following.append((design,a,validate,assess,updated,None))
    return dict(law=expr.tolist(),trials=trials,total=sum(t['score'] for t in trials)),following


@torch.no_grad()
def learn(store,budget):
    check(all(sha((HERE/k).read_bytes())==v for k,v in PARENT.items()),'retired evidence')
    records = retired.read('records')['rows'][:4]
    bases = [dict(seed=r['seed'],width=r['width'],family=r['family'],
                  bank={k:r['bank'][k] for k in ('deployed','recipient')}) for r in records]
    check([r['seed'] for r in bases]==list(range(235098,239098,1000)),'base manifest')
    active = [setup(r) for r in bases]
    active = [t for t in active if t[4].value<128]
    laws,history = [],[]
    for j in range(2):
        reports = []
        if active:
            for expr in alg.UNIT:
                reports.append(simulate(active,expr,budget)[0])
            root = np.array(max(reports,key=lambda r:r['total'])['law'])
            for term in np.vstack([alg.UNIT,-alg.UNIT]):
                child = root+term
                if child.any() and not any(t['law']==child.tolist() for t in reports):
                    reports.append(simulate(active,child,budget)[0])
            winner = np.array(max(reports,key=lambda r:r['total'])['law'])
        else:
            winner = laws[0] if laws else alg.UNIT[0]
        raw,receipt = wire.transport(store,1000001+j,'law'+str(j),alg.pack(winner))
        law = alg.unpack(raw)
        check(np.array_equal(winner,law),'law remount')
        laws.append(law)
        history.append(dict(law=law.tolist(),frame=receipt,candidates=reports))
        if j==0:
            repeated,nxt = simulate(active,law,budget)
            if reports:
                check(repeated==max(reports,key=lambda r:r['total']),'changed experiment')
            active = [(d,a,v,s,t,d.fields(t,'learn')) for d,a,v,s,t,_ in nxt]
    info = dict(history=history,probes=budget.rehearsal,terms=alg.TERMS)
    seal = sha(store.slot('training',encode(info)))
    budget.ready = True
    return laws,dict(info,seal=seal)


def exchange(store,seed,kind,wave,ids,q,pred):
    code = 10*(1+alg.SEARCH.index(kind))+wave
    key = seed+100000+10*code
    a,b = [bank.channel.make_j_frame(key+i) for i in (0,1)]
    data = np.zeros((16,32))
    data[:,:q.shape[1]],data[:,-1] = q,ids
    header = bytes.fromhex(tape.fingerprint(pred))
    wire = bank.channel.cap_j_vector(torch.from_numpy(data@a)).numpy().astype('<f8').tobytes()
    body,loan = move(header+wire)
    got = store.slot(f'query{seed}_{code}',body)
    recovered = np.frombuffer(got[32:],'<f8').reshape(16,32)@(a.T@b)@b.T
    check(got[:32]==header and np.max(abs(recovered-data))<.125,'query channel')
    decoded = np.rint(recovered).astype('<i8')
    return decoded[:,-1],torch.from_numpy(decoded[:,:q.shape[1]]).double()/65536,dict(
            digest=sha(got),key=key,loan=loan,prediction=header.hex())


def query_allowed(value):
    check(0<=value<=128,'validation count')
    return value<128


def branches(j,store,budget,laws):
    c,seed = j.c,j.seed
    validate = validation(j.u,j.w,j.x)
    d = session(c,j.u,j.w,j.x,seed,j.record['limit'],validate)
    check(validate(j.a)==128,'reference validation')
    # Negative control takes the same perfect-validation stop before inquiry.
    perfect = validation(j.u,j.w,tape.native(c,wt.subset(j.u,np.arange(192)),j.w[:192]))(c)
    check(not query_allowed(perfect) and
          torch.equal(tape.native(c,d.u,d.w),tape.native(wt.model(c,d.start.p),d.u,d.w)),
          'identity control')
    transfer = send(store,seed)
    packets = dict(canonical=d.start.p,rollback=d.start.p)
    logs = {}
    for kind in alg.SEARCH:
        state,log = d.start,[]
        for wave in (1,2):
            if not query_allowed(state.value):
                break
            law = laws[0 if kind=='twice' else wave-1]
            ids,q = d.ask(state,kind,law)
            budget.ask(seed,kind,ids,q)
            pred = d.predict(state,ids,q)
            idx,inputs,question = exchange(store,seed,kind,wave,ids,q,pred)
            y = certify(j.a,wt.subset(j.u,idx),inputs)
            g,v,p = d.fit(state,ids,q,y)
            restored,frame = transfer(kind,wave,p)
            check(np.array_equal(p,restored),'edit remount')
            out,value = d.advance(state,ids,g,v,restored,validate)
            log.append(dict(ids=ids.tolist(),tapes=q.tolist(),question=question,
                            response=tape.fingerprint(y),hits=int((pred==y).all(1).sum()),
                            frame=frame,previous=state.value,quality=value,accepted=out is not state))
            if out is state:
                break
            state = out
            if kind=='learn' and wave==1:
                packets['rollback'] = state.p
        logs[kind] = log
        packets[kind] = state.p
        budget.finish(kind,len(log))
    budget.complete()
    return packets,logs,d.start.value


def changes(logs,k):
    a,b = logs['learn'],logs[k]
    if len(a)<2 or len(b)<2:
        return 0
    def questions(r):
        return {(i,*v) for i,v in zip(r['ids'],r['tapes'],strict=True)}
    check(questions(a[0])==questions(b[0]) and a[0]['quality']==b[0]['quality'],'unequal parent')
    return len(questions(a[1])-questions(b[1]))


@torch.no_grad()
def case(row,store,budget,laws):
    j = prev.Judge(row,store,budget)
    seed = j.seed
    packets,logs,initial = branches(j,store,budget,laws)
    schedule = dict(log=sha(encode(logs)),packets={k:sha(p.tobytes()) for k,p in packets.items()})
    seal = sha(store.slot('schedule'+str(seed),encode(schedule)))
    hu,q = wt.subset(j.u,FRESH),j.w[FRESH]
    predictions = {k:certify(wt.model(j.c,p),hu,q) for k,p in packets.items()}
    predictions['lossless'] = certify(j.a,hu,q)
    stamps = {k:tape.fingerprint(y) for k,y in predictions.items()}
    recorded = sha(store.slot('forecasts'+str(seed),encode(stamps)))
    y = j.x[FRESH]
    wins = {k:set(FRESH[(t==y).all(1).numpy()].tolist()) for k,t in predictions.items()}
    check(len(wins['lossless'])==1024 and set(wins)==set(alg.ALL),'reference')
    altered = y.clone()
    altered[:,0] += 1./65536
    check((altered!=y).any(1).all().item(),'corruption')
    unique = wins['learn']-wins['twice']-wins['freeze']-wins['rollback']
    reverse = (wins['twice']&wins['freeze']&wins['rollback'])-wins['learn']
    changed = {k:changes(logs,k) for k in ('freeze','twice')}
    chain = (len(logs['learn'])==2 and logs['learn'][-1]['accepted'] and
             all(changed.values()) and bool(unique))
    score = dict(total={k:len(v) for k,v in wins.items()},changed=changed,chain=chain,
                 unique=sorted(unique),reverse=sorted(reverse),
                 pairs={k:[len(wins['learn']-v),len(v-wins['learn'])] for k,v in wins.items()})
    j.record.update(initial=initial,logs=logs,score=score,seals=[seal,recorded],
                    input_digest=tape.fingerprint(q),forecasts=stamps)
    return j.record


def panel(cases):
    t = {k:sum(r['score']['total'][k] for r in cases) for k in alg.ALL}
    best = max(alg.MATCH[1:],key=t.get)
    dep = sum(r['score']['chain'] for r in cases)
    count = {k:sum(len(r['logs'][k]) for r in cases) for k in alg.SEARCH}
    physical = 4*192+16*sum(count.values())
    return dict(total=t,best=best,physical=physical,chains=dep,signal=max(0,t['learn']-
            max(t[a] for a in alg.KNOCK)),valid=dep>=2,
            calibration={k:4*192+16*n for k,n in count.items()},
            frames=sum(v['frame']['frames'] for r in cases for log in r['logs'].values() for v in log))
