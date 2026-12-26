"""Sealed paired-reader competition on the same paid rejection log.

FRAME: readout
OFF-FRAME: recover prior native paths and improve later loan returns from a fixed log
CARRIER: catalytic_tape
REPRO: bash retrace.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether a learned observer opens a previously unreadable experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software controllers and a forward-only service, no deployed change
"""
import numpy as np
import torch

import retrace as alg
import weft as wt
import rebid_lab as service
from weft_lab import prev,old,HERE,LAB,bank,previous,tape,cap,sha,check,encode

FILE = HERE/'retrace.holo'
NONCE = b'compass-098-demo'
MANIFEST = [
    *((k,'transfer','euler',6,9,2304,2**21) for k in (235098,236098,237098,238098)),
    *((k,'transfer','analytic',6,8,2304,2**20) for k in (239098,240098,241098,242098))
]
OPEN = np.arange(1280)
FIT = OPEN[:1024]
VAL = OPEN[1024:]
FRESH = np.arange(1280,2304)


class Budget:
    def __init__(self,plan):
        self.plan = plan
        self.dispatch = []
        self.validate(MANIFEST)
        check(len(alg.ALL)==len(set(alg.ALL))==9,'arms')
        check(plan['holdouts']==['euler-retrace-235098','analytic-retrace-239098'],'panels')
        check([plan['caps'][k] for k in ('fresh jobs','live forward rows','joint fits per sender',
            'ordered readers per sender','frames per fitted observer','wall seconds',
            'peak RSS MiB')]==[4096,9216,5,25,16,1800,4096] and plan['trial_limit']==1,'limits')

    @staticmethod
    def validate(rows):
        check(len(rows)==8,'size')
        for i,r in enumerate(rows,235):
            m,t,l = ('euler',9,21) if i<239 else ('analytic',8,20)
            check(r==(i*1000+98,'transfer',m,6,t,2304,2**l),'capture manifest')

    def draw(self,row):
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


def counters(log):
    frames = [r['frame']['frames'] for r in log if 'frame' in r]
    return dict(fits=len(frames),frames=sum(frames),largest=max(frames,default=0),
                readers=sum(len(r.get('agenda',())) for r in log),
                examined=sum(r.get('examined',0)*len(r.get('agenda',())) for r in log),
                paths=sum(len(r.get('paths',())) for r in log),
                validated=256*(1+len(frames)),accepted=sum(r['accepted'] for r in log))


def train(c,seed,u,q,y,store):
    hv,h = wt.subset(u,VAL),wt.subset(u,FIT)
    qv,yv = q[VAL],y[VAL]
    def validate(model):
        return int(old.match(tape.native(model,hv,qv),yv).sum())

    def transfer(kind,gen,p):
        code = (*alg.SEARCH,'joint').index(kind)*10+gen
        result,r = service.transport(store,seed,code,p)
        check(np.array_equal(p,result) and r['frames']<=16,'program remount')
        return result,dict(r,code=code)

    archive,logs = {},{}
    for a in alg.SEARCH:
        archive[a],logs[a] = alg.extend(a,seed,c,h,q[FIT],y[FIT],validate,transfer)
    zero = wt.zero(c)
    data = wt.sites(c,h,q[FIT],y[FIT])
    joint,frame = transfer('joint',1,wt.fit([data.data(len(FIT))],'adaptive'))
    start,quality = validate(c),validate(wt.model(c,joint))
    logs['joint'] = [dict(previous=start,quality=quality,accepted=quality>start,
                          frame=frame,counts=data.counts())]
    archive['joint'] = [zero]+([joint] if quality>start else [])
    ps = archive['queue']
    check(all(np.array_equal(v[:2],ps[:2]) for a,v in archive.items() if a!='joint'),'first fit')
    packets = {a:v[-1] for a,v in archive.items()}
    packets.update(canonical=zero,first=ps[min(1,len(ps)-1)],rollback=ps[max(0,len(ps)-2)])
    stats = {a:counters(v) for a,v in logs.items()}
    for s in stats.values():
        check(s['fits']<=5 and s['readers']<=25 and s['largest']<=16,'search cap')
    return packets,archive,logs,stats


def inspect(logs,truth):
    # This is the first time the judge exposes even a digest of the hidden path.
    known = {p[0] for p in logs['queue'][0]['paths']}
    rows = {}
    for a in alg.SEARCH:
        seen = set()
        rounds = []
        for k,r in enumerate(logs[a]):
            wrong,found,mixed = [],[],[]
            for i,left,right,cut,diagonal,digest,labels in r['paths']:
                check(max(left,right)==k and (a=='replace' or i not in seen),'ancestry')
                if digest!=truth[i]:
                    wrong.append(i)
                elif labels and i not in known and i not in seen:
                    found.append(i)
                    if left!=right and not diagonal:
                        mixed.append(i)
                seen.add(i)
            rounds.append(dict(wrong=wrong,found=found,mixed=mixed,accepted=r['accepted']))
        rows[a] = rounds
    return rows


def grades(j,archive,logs,totals,q,hu):
    actual = tape.trajectory(j.a,wt.subset(j.u,FIT),q[FIT])
    true = np.stack([tape.tape(t) for t in actual],axis=1).astype('<i8')
    truth = [sha(t.tobytes()) for t in true]
    details = inspect(logs,truth)
    rounds = details['queue']
    useful = [bool(s['accepted'] and s['found']) for s in rounds]
    chain = any(x and y for x,y in zip(useful[1:],useful[2:]))
    mixed = sum(len(s['mixed']) for s in rounds if s['accepted'])
    changes = {}
    for a,programs in archive.items():
        oldwin = set()
        results = []
        for p in programs:
            z = cap.restore(wt.model(j.c,p),hu,j.x[FRESH])
            win = set(FRESH[old.match(z,j.w[FRESH])])
            results.append([len(win),len(win-oldwin),len(oldwin-win)])
            oldwin = win
        check(len(oldwin)==totals[a],'offline evaluation')
        changes[a] = results
    wins = {k:set(j.receipts[k]['wins']) for k in alg.ALL}
    comparisons = {a:[len(wins['queue']-v),len(v-wins['queue'])] for a,v in wins.items()}
    return dict(total=totals,paths=details,truth=sha(encode(truth)),changes=changes,pairs=comparisons,
                opaque=len(FIT)-len(logs['queue'][0]['paths']),chain=chain,mixed=mixed)


@torch.no_grad()
def case(row,store,budget):
    j = prev.Judge(row,store,budget)
    c,seed = j.c,j.seed
    check(bank.fingerprints(wt.model(c,wt.zero(c)))==bank.fingerprints(c),'reset')
    u = wt.subset(j.u,OPEN)
    q = cap.restore(c,u,j.x[OPEN])
    first = service.commit_wave(store,seed,0,dict(start=(OPEN,q)))
    y,_ = service.submit(j,budget,'start',OPEN,q)
    def immutable():
        return [tape.fingerprint(q),tape.fingerprint(y),sha(torch.stack(u).numpy().tobytes()),
                bank.fingerprints(c)]
    before = immutable()
    packets,archive,logs,stats = train(c,seed,u,q,y,store)
    check(immutable()==before,'changed log')
    schedule = dict(reads=sha(encode(logs)),programs={a:sha(v.tobytes()) for a,v in packets.items()},
                    log=before)
    sealed = sha(store.slot('schedule'+str(seed),encode(schedule)))
    # Only now construct any held-out query.
    hu = wt.subset(j.u,FRESH)
    qs = {a:(FRESH,cap.restore(wt.model(c,packets[a]),hu,j.x[FRESH])) for a in alg.ALL}
    second = service.commit_wave(store,seed,1,qs)
    totals = {}
    for a in alg.ALL:
        _,ok = service.submit(j,budget,a,*qs[a])
        totals[a] = int(ok.sum())
    budget.complete()
    score = grades(j,archive,logs,totals,q,hu)
    j.record.update(score=score,logs=logs,cost=stats,seals=[first,sealed,second])
    return j.record


def panel(cases):
    total = {a:sum(r['score']['total'][a] for r in cases) for a in alg.ALL}
    best = max(alg.ALL[1:],key=total.get)
    signal = max(0,total['queue']-max(total[a] for a in alg.REMOVAL))
    chains = sum(r['score']['chain'] for r in cases)
    mixed = sum(r['score']['mixed'] for r in cases)
    physical = sum(len(v['ids']) for r in cases for v in r['calls'].values())
    check(physical==4*(1280+1024*len(alg.ALL)),'service calls')
    return dict(total=total,best=best,signal=signal,chains=chains,mixed=mixed,
                valid=chains>=2 and mixed>=4,physical=physical,query_bytes=physical*256,
                reply_bytes=physical*96,opening=sum(len(r['calls']['start']['wins']) for r in cases),
                frames=sum(s['frames'] for r in cases for s in r['cost'].values()))
