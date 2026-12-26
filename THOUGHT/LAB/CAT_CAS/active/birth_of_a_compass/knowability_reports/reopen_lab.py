"""Metered training replicas, sealed program transport, held-out service and path grading.

FRAME: readout
OFF-FRAME: predict which CatOS histories warrant paid reinterpretation
CARRIER: catalytic_tape
REPRO: bash reopen.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer a learned experiment for retracting prior beliefs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded CPU service and locally simulated teachers, no deployed change
"""
import numpy as np
import torch

import reopen as alg
import retrace as rt
import retrace_lab as last
import rebid_lessons as wire
import audit_retrace as retired
from retrace_lab import prev,bank,previous,service,wt,cap,tape,sha,encode,check,HERE,LAB,OPEN,FRESH
from _lib.evidence.compass import move

FILE = HERE/'reopen.holo'
NONCE = b'compass-099-demo'
MANIFEST = [
    *((s,'transfer','ordinary',4,12,2304,2**21) for s in (243099,244099,245099,246099)),
    *((s,'transfer','analytic',5,8,2304,2**19) for s in (247099,248099,249099,250099))
]
PARENT = {'retrace.holo':'5a0216ed1526e69e440f62ff928477eb860447ac594f46fbbe54fbd90f76b1fa',
          'retrace_records.json':'0ffe2f141b5938622e5518db1895edbeaee30be6e1b872fbd33e2b1b99801b9a'}


class Budget:
    def __init__(self,plan):
        self.plan,self.dispatch,self.ready = plan,[],False
        self.validate(MANIFEST)
        check(len(alg.ALL)==len(set(alg.ALL))==12,'arms')
        check(plan['holdouts']==['ordinary-reopen-243099','odd-reopen-247099'],'panels')
        check([plan['caps'][k] for k in ('fresh jobs','live rows','local rereads per sender',
            'fits per sender','frames per weight edit','practice replicas','teacher rereads',
            'policy bytes','wall seconds','peak RSS MiB')]==[4096,9216,1024,3,16,8,16384,1024,1800,4096]
            and plan['trial_limit']==1,'limits')

    @staticmethod
    def validate(rows):
        check(len(rows)==8,'size')
        for i,r in enumerate(rows,243):
            m,d,t,l = ('ordinary',4,12,21) if i<247 else ('analytic',5,8,19)
            check(r==(i*1000+99,'transfer',m,d,t,2304,2**l),'capture manifest')

    def draw(self,row):
        check(self.ready,'unsealed programs')
        if self.dispatch:
            self.complete()
        i = len(self.dispatch)
        check(i<8 and row==MANIFEST[i],'capture order')
        self.dispatch.append(row[0])
        self.calls = []

    def ask(self,seed,k,ids):
        sequence = ('start',*alg.ALL)
        i = len(self.calls)
        check(seed==self.dispatch[-1] and i<len(sequence) and sequence[i]==k,'dispatch')
        check(ids.dtype.kind=='i' and np.array_equal(ids,FRESH if i else OPEN),'row selection')
        self.calls.append(k)

    def complete(self):
        check(self.calls==['start',*alg.ALL],'incomplete calls')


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


def practice(store,r,generation):
    c = retired.model(r,'deployed')
    teacher = rt.view(c,wt.zero(c),'sample',r['seed'],generation)
    seed = 3000000+10*r['seed']+generation
    rng = np.random.default_rng(seed)
    u = tuple(torch.from_numpy(rng.standard_normal((1280,9,3))*3.).unbind(1))
    w = torch.from_numpy(rng.integers(-2097152,2097153,(1280,12))).double()/65536
    x = tape.native(teacher,u,w)
    q = cap.restore(c,u,x)
    y = tape.native(teacher,u,q)
    truth = alg.path_digests(teacher,u,q)
    session = alg.Session(c,u,q,y,send(store,seed))
    info = dict(seed=seed,base=r['seed'],replica=generation,proposal=tape.fingerprint(q),
                reply=tape.fingerprint(y),truth=sha(encode(truth)),initial=session.initial)
    return session,truth,info


@torch.no_grad()
def learn(store,budget):
    check(all(sha((HERE/k).read_bytes())==v for k,v in PARENT.items()),'changed practice bases')
    # Whitelist deployment metadata. No prior weights, hidden paths or replies.
    rows = retired.read('records')['rows'][:4]
    bases = [dict(seed=r['seed'],width=r['width'],family=r['family'],
                  bank={k:r['bank'][k] for k in ('deployed','recipient')}) for r in rows]
    check([r['seed'] for r in bases]==list(range(235098,239098,1000)),'retired manifest')
    runs = [practice(store,r,g) for r in bases for g in (1,2)]
    programs,frames,banks = {},{},[]
    active = [(s,s.start,t,info) for s,t,info in runs if s.initial['accepted']]
    for j,name in enumerate(('first','second')):
        trials = [alg.consequences(t,s,state) for s,state,t,_ in active]
        bank_info = []
        for t,(_,_,_,info) in zip(trials,active,strict=True):
            x,y,new = t
            bank_info.append(dict(seed=info['seed'],features=sha(x.tobytes()),
                                  reward=y.tolist(),reads=sha(encode([alg.fp(new[i]) for i in alg.FIT]))))
        banks.append(bank_info)
        for sham in (False,True):
            k = ('sham' if sham else '')+name
            if trials:
                x = np.concatenate([t[0] for t in trials])
                y = np.concatenate([np.roll(t[1],512) if sham else t[1] for t in trials])
                raw = alg.grow(x,y)
            elif j:
                raw = programs['shamfirst' if sham else 'first']
            else:
                raw = alg.grow(np.zeros((1,len(alg.NAMES)),np.float32),np.zeros(1))
            programs[k],frames[k] = wire.transport(store,990001+j+2*int(sham),k,raw)
        if not j:
            following = []
            for (x,_,answers),(s,state,t,info) in zip(trials,active,strict=True):
                ids = alg.select('learn',x,programs,info['seed'],1)
                new,rec = s.update(state,'learn',1,ids,answers)
                info['experiment'] = rec
                if rec['accepted']:
                    following.append((s,new,t,info))
            active = following
    reads = 1024*sum(map(len,banks))
    check(len(runs)==8 and reads<=16384 and len(programs)==4,'practice budget')
    report = dict(frames=frames,banks=banks,rereads=reads,replicas=[v[2] for v in runs],
                  features=alg.NAMES)
    seal = sha(store.slot('training',encode(dict(training=sha(encode(report))))))
    budget.ready = True
    return programs,dict(report,seal=seal)


def review(initial,logs,truth,wins):
    start = initial['proposed']
    result = {}
    for k,log in logs.items():
        ledger,history = start.copy(),[]
        for s in log:
            ids = s['read']
            trial = ledger.copy()
            for i,v in zip(ids,s['proposed'],strict=True):
                if k!='withhold' or trial[i] is None:
                    trial[i] = v
            check(sha(encode(trial))==s['ledger'],'replacement')
            fixed = [i for i in ids if ledger[i] not in (None,truth[i]) and trial[i]==truth[i]]
            extra = [i for i in ids if ledger[i]!=truth[i] and trial[i]==truth[i]]
            losses = [i for i in ids if ledger[i]==truth[i] and trial[i]!=truth[i]]
            history.append(dict(fixed=fixed,gained=extra,lost=losses,
                             wrong=sum(t is not None and t!=v for t,v in zip(trial,truth,strict=True)),
                             novel=sorted(set(extra)-set(s.get('first_only',ids)))))
            if s['accepted']:
                ledger = trial
        result[k] = history
    mine = result['learn']
    both = len(mine)==2 and logs['learn'][-1]['accepted']
    hit = wins['learn'].difference(*(wins[k] for k in ('withhold','twice','rollback')))
    reverse = (wins['withhold']&wins['twice']&wins['rollback'])-wins['learn']
    return dict(total={a:len(w) for a,w in wins.items()},histories=result,truth=sha(encode(truth)),
                initial_wrong=sum(t is not None and t!=v for t,v in zip(start,truth,strict=True)),
                unique=sorted(hit),reverse=sorted(reverse),
                dependent=bool(both and mine[0]['fixed'] and mine[1]['novel'] and hit),
                pairs={k:[len(wins['learn']-v),len(v-wins['learn'])] for k,v in wins.items()})


@torch.no_grad()
def case(row,store,budget,programs):
    j = prev.Judge(row,store,budget)
    c,seed = j.c,j.seed
    u = wt.subset(j.u,OPEN)
    q = cap.restore(c,u,j.x[OPEN])
    s0 = service.commit_wave(store,seed,0,dict(start=(OPEN,q)))
    y,_ = service.submit(j,budget,'start',OPEN,q)
    def freeze():
        return [tape.fingerprint(q),tape.fingerprint(y),sha(torch.stack(u).numpy().tobytes()),
                bank.fingerprints(c)]
    before = freeze()
    s = alg.Session(c,u,q,y,send(store,seed))
    logs,packets = s.search(seed,programs)
    check(before==freeze() and set(packets)==set(alg.ALL),'log or packets')
    for k,log in logs.items():
        check(len(log)<=2 and sum(len(v['read']) for v in log)<=(2048 if k=='unlimited' else 1024),
              'read cost')
    schedule = dict(log=before,history=sha(encode([s.initial,logs])),
                    programs={k:sha(p.tobytes()) for k,p in packets.items()})
    seal = sha(store.slot('schedule'+str(seed),encode(schedule)))
    hu = wt.subset(j.u,FRESH)
    qs = {k:(FRESH,cap.restore(wt.model(c,packets[k]),hu,j.x[FRESH])) for k in alg.ALL}
    s1 = service.commit_wave(store,seed,1,qs)
    for k in alg.ALL:
        service.submit(j,budget,k,*qs[k])
    budget.complete()
    truth = alg.path_digests(j.a,u,q)
    wins = {k:set(j.receipts[k]['wins']) for k in alg.ALL}
    score = review(s.initial,logs,truth,wins)
    j.record.update(initial=s.initial,logs=logs,score=score,seals=[s0,seal,s1])
    return j.record


def panel(cases):
    t = {k:sum(r['score']['total'][k] for r in cases) for k in alg.ALL}
    best = max(alg.MATCHED[1:]+('first','rollback'),key=t.get)
    dep = sum(r['score']['dependent'] for r in cases)
    physical = sum(len(c['ids']) for r in cases for c in r['calls'].values())
    check(physical==4*(1280+1024*len(alg.ALL)),'physical calls')
    return dict(total=t,best=best,physical=physical,dependent=dep,
                signal=max(0,t['learn']-max(t[k] for k in alg.KNOCK)),
                valid=dep>=2 and t['learn']>=t['unlimited'],
                rereads={a:sum(len(v['read']) for r in cases for v in r['logs'][a]) for a in alg.SEARCH},
                frames=sum(r['initial']['frame']['frames']+sum(v['frame']['frames']
                           for logs in r['logs'].values() for v in logs) for r in cases))
