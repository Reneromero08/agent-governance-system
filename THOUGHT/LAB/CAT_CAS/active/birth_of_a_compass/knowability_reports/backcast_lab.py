"""Separate the original-model judge, scarce sender calls and local proposals.

FRAME: readout
OFF-FRAME: certify a proposed return by forwarding it through the original source
CARRIER: catalytic_tape
REPRO: bash backcast.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a failed test into labeled experience and a transferable repair experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software, forward service, local trace access, no hardware or space claim
"""
import base64
import zlib
from collections import Counter
import numpy as np
import torch

import afterimage_lab as cap
import backcast as alg
import recoup_bank as bank
import recoup_lab as tape
from recoup_bank import HERE,LAB,previous,check,sha,encode,channel

FILE = HERE/'backcast.holo'
NONCE = b'compass-093-demo'
MANIFEST = [
    (181093,'learn','ordinary',4,4,512),
    (182093,'select','ordinary',4,4,512),
    *((s,'transfer','euler',5,5,1024) for s in (183093,184093,185093,186093)),
    *((s,'transfer','analytic',6,5,1024) for s in (187093,188093,189093,190093))
]


class Budget:
    def __init__(self,plan):
        self.plan = plan
        self.used = {}
        self.validate(MANIFEST)

    def validate(self,rows):
        expected = []
        for i in range(181,191):
            role = {181:'learn',182:'select'}.get(i,'transfer')
            shape = (('ordinary',4,4,512) if i<183 else ('euler',5,5,1024) if i<187
                     else ('analytic',6,5,1024))
            expected.append((i*1000+93,role,*shape))
        check(rows==expected,'manifest')
        check(self.plan['holdouts']==['euler-backcast-183093','analytic-backcast-187093'],'panels')
        caps = self.plan['caps']
        check([caps[k] for k in ('practice tapes','target tapes','forward rows','policy bytes')]
              ==[1024,4096,10240,256] and self.plan['trial_limit']==1,'budget')

    def draw(self,row):
        seed = row[0]
        i = len(self.used)
        check(seed not in self.used and i<len(MANIFEST) and row==MANIFEST[i],'capture')
        if i:
            check(set(self.used[MANIFEST[i-1][0]])=={'initial',*alg.ALL},'unfinished capture')
        self.used[seed] = {}

    def ask(self,seed,name,idx):
        check(seed in self.used and seed==next(reversed(self.used)),'unknown sender')
        calls = self.used[seed]
        n = MANIFEST[len(self.used)-1][-1]
        check(name not in calls and name in ('first_call',*alg.ALL),'duplicate or bad arm')
        if name=='first_call':
            check(not calls and np.array_equal(idx,np.arange(n)),'bad first query')
        else:
            check('initial' in calls and np.array_equal(idx,self.misses),'bad second query')
        calls['initial' if name=='first_call' else name] = len(idx)

    def close(self):
        check(list(self.used)==[m[0] for m in MANIFEST],'absent capture')
        for seed,calls in self.used.items():
            check(set(calls)=={'initial',*alg.ALL},'missing call')
        return self.used


def exchange(w,seed):
    vals = tape.tape(w)
    data = np.zeros((len(vals),32))
    data[:,:vals.shape[1]] = vals
    a,b = channel.make_j_frame(seed),channel.make_j_frame(seed+1)
    wire = channel.cap_j_vector(torch.from_numpy(data@a)).numpy()
    recovered = wire@(a.T@b)@b.T
    check(wire.nbytes==len(vals)*256 and np.max(np.abs(data-recovered))<.125,'query channel')
    result = torch.from_numpy(np.rint(recovered[:,:vals.shape[1]]))/alg.UNIT
    check(torch.equal(result,w),'damaged question')
    return result,sha(wire.tobytes())


def pack(w):
    return base64.b64encode(zlib.compress(tape.tape(w).astype('<i8').tobytes())).decode()


def match(a,b):
    return torch.eq(a,b).all(dim=1).numpy()


class Judge:
    def __init__(self,row,store,budget):
        budget.draw(row)
        self.budget = budget
        seed,role,mode,d,t,n = row
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.u = tuple(torch.from_numpy(rng.standard_normal((n,t,3))*3.).unbind(1))
        self.w = torch.from_numpy(rng.integers(-524288,524289,(n,2*d))).double()/alg.UNIT
        self.a,b,meta = store.capture(seed,mode,d,(self.w,self.u))
        self.c = bank.make_block(mode,d)
        for p,q in zip(self.c.parameters(),b.parameters(),strict=True):
            p.copy_(q)
        check(cap.same_wire(self.c,b),'model projection')
        self.x = tape.native(self.a,self.u,self.w)
        check(torch.equal(cap.restore(self.a,self.u,self.x),self.w),'original undo')
        edit = self.w.clone()
        edit[:,0] += 1./alg.UNIT
        check(not match(tape.native(self.a,self.u,edit),self.x).any(),'one tick accepted')
        self.receipts = {}
        self.record = dict(seed=seed,role=role,family=mode,width=d,steps=t,n=n,bank=meta,
                           endpoint=tape.fingerprint(self.x),origin=tape.fingerprint(self.w),
                           calls=self.receipts)

    def challenge(self,names,idx,proposal):
        for name in names:
            self.budget.ask(self.seed,name,idx)
        check(tuple(proposal.shape)==(len(idx),self.w.shape[1]),'query shape')
        body,wire = exchange(proposal,self.seed)
        answer = tape.native(self.a,tuple(h[idx] for h in self.u),body)
        ok = match(answer,self.x[idx])
        check(np.array_equal(ok,match(body,self.w[idx])),'invalid certification')
        key = names[0]
        self.receipts[key] = dict(arms=list(names),proposal=pack(body),wire=wire,
                                  reply=tape.fingerprint(answer),recovered=idx[ok].tolist())
        return answer,ok


def fixed(view,target,reply):
    answers = view.cuts()
    choices = view.analytic(answers)
    proposals = dict(raw=view.guess+target-reply,input=2*view.guess-view.next,
                     output=answers[:,-1])
    proposals.update({k:answers[view.row,v] for k,v in choices.items()})
    return proposals,choices,answers


def elected(view,readers):
    choices,proposals = {},{}
    for name in alg.VARIANTS+alg.EXTRAS:
        reader = readers[name if name in alg.VARIANTS else 'learned']
        cut = view.last if name=='end' else reader.choose(view,rollback=name=='rollback')
        choices[name] = cut
        proposals[name] = view.unwind(reader.op,cut)
    return proposals,choices


def case(row,store,budget,prior,readers):
    seed,role,mode,d,t,n = row
    practice = role!='transfer'
    check(practice==(readers is None),'out of order')
    judge = Judge(row,store,budget)
    c,x,u = judge.c,judge.x,judge.u
    z = cap.restore(c,u,x)
    y,ok = judge.challenge(('first_call',),np.arange(n),z)
    idx = np.flatnonzero(~ok)
    check(len(idx)>0,'no examples')
    budget.misses = idx.copy()
    h = tuple(a[idx] for a in u)
    view = alg.Views(c,h,x[idx],y[idx],prior)
    check(torch.equal(view.guess,z[idx]),'inconsistent local inverse')
    # Commit all second questions before seeing any of the replies.
    if practice:
        proposals,choices = {'learned':view.next},{}
    else:
        proposals,choices = elected(view,readers)
    baseline,cuts,answers = fixed(view,x[idx],y[idx])
    proposals.update(baseline)
    choices.update(cuts)
    counts = {}
    example = None
    teacher = None
    for name,proposed in proposals.items():
        names = alg.VARIANTS+alg.EXTRAS if practice and name=='learned' else (name,)
        v,passed = judge.challenge(names,idx,proposed)
        counts.update({k:int(passed.sum()) for k in names})
        if name=='learned':
            if practice:
                teaching = alg.Views(c,h,y[idx],v,prior)
                check(torch.equal(teaching.guess,view.next),'teacher input')
                check(np.array_equal(match(teaching.next,z[idx]),passed),'two-cycle identity')
                teacher = teaching,teaching.supervision(z[idx])
            elif passed.any():
                r = np.flatnonzero(passed)[0]
                j = choices[name][r]
                example = dict(row=int(idx[r]),cut=int(j),P=view.p[r,j].tolist(),
                               Q=view.q[r,j].tolist(),first=tape.tape(view.guess)[r].tolist(),
                               second=tape.tape(proposed)[r].tolist())
    check(set(counts)==set(alg.ALL),'missing arm')
    possible = torch.eq(answers,judge.w[idx,None,:]).all(2).numpy()
    judge.record.update(misses=idx.tolist(),repairs=counts,example=example,
                        cuts={k:v.tolist() for k,v in choices.items()},
                        possible=idx[possible.any(1)].tolist(),
                        multiplicity=dict(Counter(possible.sum(1).tolist())))
    return judge.record,teacher
