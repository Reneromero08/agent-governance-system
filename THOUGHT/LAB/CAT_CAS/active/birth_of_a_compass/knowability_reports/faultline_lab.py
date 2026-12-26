"""Native export path, isolated terminal service and transfer across reversible frames.

FRAME: readout
OFF-FRAME: isolate a numerical change on local CatOS model handoff
CARRIER: catalytic_tape
REPRO: bash faultline.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn failed invariants into reusable experiment programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software fidelity under a terminal-only test interface, no installed changes
"""
from copy import deepcopy
import json
import numpy as np
import torch
import faultline as alg
import recoup_bank as bank
from recoup_bank import HERE,LAB,previous,sha,check,encode,channel,HoloDriveV5
from _lib.evidence.compass import move

FILE = HERE/'faultline.holo'
NONCE = b'compass-101-demo'
OLD = HERE/'resound.holo'
PRIOR = '6b4c391275e0357a77330f31434d0314d3dd43fbf0306a55012ac922a242f8c2'
TRAIN = list(range(251100,255100,1000))
PANELS = {'euler-faultline-261101':('euler',6,list(range(261101,265101,1000))),
          'analytic-faultline-265101':('analytic',5,list(range(265101,269101,1000)))}


def fixtures(seed):
    nonce = b'compass-100-demo'
    disk,_ = HoloDriveV5.mount(OLD,master_nonce=nonce,full_audit=True)
    key = 'block'+str(seed)
    try:
        g = json.loads(disk.get_slot(key,'origin'))
    finally:
        disk.close()
    vault = bank.CatOSHoloV5Vault(OLD,key,nonce)
    a,b = [bank.make_block('ordinary',4) for _ in range(2)]
    vault.cold_mount_into(a,generation=g)
    vault.cold_mount_into(b,generation=g+1)
    return a,b,dict(prior=g,deployed=g+1,source=bank.fingerprints(a),recipient=bank.fingerprints(b))


def jobs(seed,n,d):
    rng = np.random.default_rng(7010000+seed)
    tapes = rng.integers(-2048,2049,(n,2*d)).tolist()
    ends = rng.standard_normal((n,2,3))*3.
    return list(zip(tapes,ends,strict=True))


class Path:
    def __init__(self,a,b):
        assert bank.fingerprints(deepcopy(a).float().double())==bank.fingerprints(b)
        self.a,self.b,self.mid = a,b,deepcopy(a)
        self.tensors,self.changes = [],[]
        ma,mb,mc = [m.state_dict() for m in (a,b,self.mid)]
        assert list(ma)==list(mb)==list(mc)
        for name,x in ma.items():
            y,z = mb[name],mc[name]
            for k in (x,y,z):
                assert k.dtype==torch.float64 and torch.isfinite(k).all()
            ids = (x.flatten()!=y.flatten()).nonzero().flatten().tolist()
            if ids:
                self.tensors.append((x,y,z,torch.tensor(ids),len(self.changes)))
                for i in ids:
                    self.changes.append([name,i,float(x.flatten()[i]),float(y.flatten()[i])])
        self.k = len(self.changes)
        assert self.k>1
        self.last = 0

    def at(self,j):
        assert 0<=j<=self.k
        if j==0:
            return self.a
        if j==self.k:
            return self.b
        lo,hi = sorted([j,self.last])
        for x,y,z,ids,start in self.tensors:
            if hi<=start or lo>=start+len(ids):
                continue
            idx = ids[max(0,lo-start):hi-start]
            src = y if j>self.last else x
            # Some deterministic QR buffers have column-major strides.
            flat = z.flatten().clone()
            flat[idx] = src.flatten()[idx]
            z.copy_(flat.view_as(z))
        self.last = j
        return self.mid


class Terminal:
    def __init__(self,path,w,end,control=False):
        self.path,self.end,self.control = path,end,control
        self.w = torch.tensor([w],dtype=torch.float64)/65536.
        self.cache = {}

    def __call__(self,i,j):
        check(type(i) is int and type(j) is int and 0<=i<=alg.N and 0<=j<=self.path.k,'coordinate')
        if (i,j) not in self.cache:
            u,v = self.end
            h = torch.from_numpy(u+(v-u)*(i/alg.N)).reshape(1,3)
            m = self.path.at(0 if self.control else j)
            y = m.step_forward(self.w,h)
            check(torch.equal(m.step_inverse(y,h),self.w),'native reversal')
            z = y*65536
            check(torch.isfinite(z).all().item() and torch.equal(z,z.round()) and
                  z.abs().max()<2**45,'lattice')
            self.cache[i,j] = z.long()[0].tolist()
        return self.cache[i,j].copy()

    def receipt(self):
        return [[i,j,y] for (i,j),y in self.cache.items()]


def certify(t,service):
    if t['witness'] is None:
        return
    i,j = t['witness']
    keys = [(i,k) for k in (0,service.path.k,j,j+1)]
    assert all(list(k) in t['asks'] for k in keys)
    a,b,l,r = [service.cache[key] for key in keys]
    check(a!=b and l!=r and t['opening']==i,'invalid witness')
    t['entry'] = service.path.changes[j]


def transfer(store,slot,data,key):
    body = encode(data)
    check(0<len(body)<=256,'program size')
    raw = body.ljust(256,b'\0')
    a,b = [channel.make_j_frame(key+i) for i in (0,1)]
    nums = np.frombuffer(raw,'<u4').reshape(2,32)
    wire = channel.cap_j_vector(torch.from_numpy(nums.astype(float)@a)).numpy().astype('<f8').tobytes()
    payload,receipt = move(wire)
    got = store.slot(slot,payload)
    def recover(buf):
        check(sha(buf)==sha(wire),'wire digest')
        z = np.frombuffer(buf,'<f8').reshape(2,32)@(a.T@b)@b.T
        check(np.max(abs(z-np.rint(z)))<.01,'wire error')
        restored = np.rint(z).astype('<u4').tobytes()
        check(restored==raw,'program changed')
        return json.loads(restored.rstrip(b'\0'))
    try:
        recover(bytes([got[0]^1])+got[1:])
    except RuntimeError:
        pass
    else:
        raise RuntimeError('accepted damaged frame')
    return recover(got),dict(key=key,loan=receipt,body=sha(raw),wire=sha(got),used=len(body))


def practice(store):
    assert sha(OLD.read_bytes())==PRIOR
    live = alg.Reducer(mutable=True)
    rows,traces = [],[]
    for s in TRAIN:
        a,b,meta = fixtures(s)
        path = Path(a,b)
        for j,(w,ends) in enumerate(jobs(s,2,4)):
            q = Terminal(path,w,ends)
            t = alg.explore(q,w,path.k,s,j,'practice',live,alg.IMMEDIATE,alg.CAP)
            certify(t,q)
            traces.append(t)
            rows.append(dict(seed=s,job=j,bank=meta,terminal=q.receipt(),k=path.k,trace=t))
    count = sum(len(t['asks']) for t in traces)
    assert count<=512
    programs,receipts = {},{}
    schedules = {k:alg.compile_checks(traces,shuffle=k=='shuffle',constant=k=='constant')
                 for k in ('learn','constant','shuffle')}
    branch,receipts['branch'] = transfer(store,'branch',dict(rule=live.rule,
                      test=list(alg.RULES[live.rule])),1010000)
    assert branch['test']==list(alg.RULES[branch['rule']])
    for i,(k,info) in enumerate(schedules.items(),1):
        law,receipts[k] = transfer(store,k,info['law'],1010000+i)
        programs[k] = [branch['rule'],law]
    evidence = dict(rows=rows,lessons=live.lessons,schedules=schedules,receipts=receipts,
                    programs=programs,calls=count)
    seal = sha(store.slot('practice',encode(evidence)))
    return dict(**evidence,seal=seal)


def solved(t):
    return t['witness'] is not None


def play(store,key,practice):
    mode,d,seeds = PANELS[key]
    programs = practice['programs']
    starts = {k:practice['calls'] if k in alg.TRAINED else 0 for k in alg.ARMS}
    costs = starts.copy()
    wins = {k:0 for k in alg.ARMS}
    attempted = {k:0 for k in alg.ARMS}
    cases = []
    online = alg.Reducer(mutable=True)
    for s in seeds:
        work = jobs(s,24,d)
        w = torch.tensor([v[0] for v in work],dtype=torch.float64)/65536
        u = torch.from_numpy(np.array([v[1][0] for v in work]))
        a,b,meta = store.capture(s,mode,d,(w,[u]))
        path = Path(a,b)
        rows = []
        for j,(w,ends) in enumerate(work):
            q = Terminal(path,w,ends)
            if j==0:
                ctrl = Terminal(path,w,ends,True)
                t = alg.explore(ctrl,w,path.k,s,j,'learn',*alg.policy('learn',programs,online),alg.CAP)
                check(not solved(t) and t['opening'] is None,'false positive')
                control = dict(trace=t,terminal=ctrl.receipt())
            traces = {}
            for arm in alg.ARMS:
                allowance = alg.LIMIT-costs[arm]
                if allowance<=0:
                    continue
                r,law = alg.policy(arm,programs,online)
                t = alg.explore(q,w,path.k,s,j,arm,r,law,allowance)
                certify(t,q)
                traces[arm] = t
                used = len(t['asks'])
                check(0<used<=min(alg.CAP,allowance),'charge')
                attempted[arm] += 1
                costs[arm] += used
                wins[arm] += int(solved(t))
            rows.append(dict(job=j,traces=traces,terminal=q.receipt()))
        case = dict(seed=s,family=mode,width=d,k=path.k,bank=meta,rows=rows,control=control)
        case['seal'] = sha(store.slot('cases'+str(s),encode(case)))
        cases.append(case)
        print(s,wins['learn'],costs['learn'],'leader',max(wins,key=wins.get),max(wins.values()),flush=True)
    chains,reverse = [],[]
    deferred = False
    for c in cases:
        for row in c['rows']:
            tr = row['traces']
            if 'learn' not in tr:
                continue
            t = tr['learn']
            deferred |= t['skipped']>0
            if 'remove' not in tr:
                continue
            if solved(t) and not t['corner'] and all(t['cuts']) and not solved(tr['remove']):
                chains.append([c['seed'],row['job']])
            if not solved(t) and solved(tr['remove']):
                reverse.append([c['seed'],row['job']])
    eligible = (len(chains)>=12 and bool(practice['lessons']) and
                practice['schedules']['learn']['support']>0 and deferred)
    best = max(alg.ARMS[1:],key=wins.get)
    return dict(cases=cases,totals=wins,charges=costs,attempted=attempted,best=best,valid=eligible,
                signal=max(0,wins['learn']-max(wins[k] for k in alg.KNOCK)),
                chains=chains,reverse=reverse,cold_lessons=online.lessons)
