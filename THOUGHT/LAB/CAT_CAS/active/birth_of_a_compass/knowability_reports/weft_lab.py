"""Metered forward service, cold CAT_CHAT program transfer and ordered batches.

FRAME: readout
OFF-FRAME: one paid return per loan on a shared reversible sender
CARRIER: catalytic_tape
REPRO: bash weft.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer a learned inverse into the next experiment across loans
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software with a forward service and local weight updates only
"""
import numpy as np
import torch

import weft as alg
import replant_lab as prev
from replant_lab import HERE,LAB,old,bank,previous,check,sha,encode,cap,tape
from _lib.evidence.compass import move

FILE = HERE/'weft.holo'
NONCE = b'compass-096-demo'
MANIFEST = [
    *((s,'transfer','euler',7,10,2560,1048576) for s in (219096,220096,221096,222096)),
    *((s,'transfer','analytic',6,6,2560,524288) for s in (223096,224096,225096,226096))
]
SEED = np.arange(512)
POOL = np.arange(512,1536)


def rest(ids):
    return np.r_[np.setdiff1d(POOL,ids),np.arange(1536,2560)]


class Budget:
    def __init__(self,plan):
        self.plan = plan
        self.dispatch = []
        self.validate(MANIFEST)
        check(plan['holdouts']==['euler-weft-219096','analytic-weft-223096'],'panels')
        check([plan['caps'][k] for k in ('target tapes','forward rows','update fits per sender',
              'parameter frames per sender','wall seconds','peak RSS MiB')]==
              [10240,10240,4,40,1800,4096] and plan['trial_limit']==1,'budget')
        check(len(alg.ALL)==len(set(alg.ALL))==13,'arm count')

    @staticmethod
    def validate(rows):
        check(len(rows)==8,'manifest count')
        for k,row in enumerate(rows,219):
            shape = ('euler',7,10,2560,2**20) if k<223 else ('analytic',6,6,2560,2**19)
            check(row==(1000*k+96,'transfer',*shape),'manifest row')

    def draw(self,row):
        if self.dispatch:
            self.complete()
        k = len(self.dispatch)
        check(k<8 and row==MANIFEST[k],'wrong capture')
        self.dispatch.append(row[0])
        self.stages = {a:[] for a in alg.ALL}

    def ask(self,seed,arm,wave,ids):
        check(seed==self.dispatch[-1] and arm in self.stages,'wrong arm')
        history = self.stages[arm]
        check(0<=wave<3 and wave==len(history) and ids.dtype.kind=='i','wrong phase')
        if wave==0:
            check(np.array_equal(ids,SEED),'wrong first set')
        if wave==1:
            check(ids.shape==(256,) and len(np.unique(ids))==256 and np.isin(ids,POOL).all(),
                  'wrong second set')
        if wave==2:
            check(np.array_equal(ids,rest(history[1])),'wrong last set')
        history.append(ids.copy())

    def complete(self):
        for waves in self.stages.values():
            check(len(waves)==3 and np.array_equal(np.sort(np.concatenate(waves)),
                                                  np.arange(2560)),'missing return')


def transfer(store,seed,wave,packets):
    check(list(packets)==list(alg.ALL) and wave in (1,2),'packet order')
    d = len(packets[alg.ALL[0]])
    n = (d+31)//32
    check(n<=20,'frame cap')
    data = np.zeros((len(alg.ALL),32*n))
    for i,name in enumerate(alg.ALL):
        data[i,:d] = packets[name]
    a,b = [old.channel.make_j_frame(seed+10*wave+j) for j in (1,2)]
    signal = old.channel.cap_j_vector(torch.from_numpy(data.reshape(-1,32)@a)).numpy()
    body,receipt = move(signal.astype('<f8').tobytes())
    key = f'edit{seed}_{wave}'
    raw = store.slot(key,body)
    out = np.frombuffer(raw,dtype='<f8').reshape(-1,32)@(a.T@b)@b.T
    out = out.reshape(data.shape)
    check(np.max(np.abs(data-out))<.125,'broken parameter transport')
    decoded = np.rint(out[:,:d]).astype('<i2')
    return dict(zip(alg.ALL,decoded,strict=True)),dict(slot=key,frames=n,wire=sha(raw),loan=receipt)


def questions(c,u,x,packets,groups):
    # All indices here refer to the currently exposed slice.
    return {arm:cap.restore(alg.model(c,packets[arm]),alg.subset(u,ids),x[ids])
            for arm,ids in groups.items()}


def wave_calls(judge,store,budget,wave,groups,qs):
    seed = judge.seed
    seal = {arm:dict(ids=sha(ids.astype('<i8').tobytes()),q=tape.fingerprint(qs[arm]))
            for arm,ids in groups.items()}
    check(list(groups)==list(qs)==list(alg.ALL),'arm mismatch')
    body = store.slot(f'wave{seed}_{wave}',encode(seal))
    replies,cache,records = {},{},{}
    physical = 0
    for arm,ids in groups.items():
        budget.ask(seed,arm,wave,ids)
        q = qs[arm]
        check(q.shape==(len(ids),2*judge.c.d_half) and q.abs().max()<2**29,'shape')
        key = encode(seal[arm])
        if key not in cache:
            reconstructed,wire = old.exchange(q,seed)
            y = tape.native(judge.a,alg.subset(judge.u,ids),reconstructed)
            ok = old.match(y,judge.x[ids])
            check(np.array_equal(ok,old.match(q,judge.w[ids])),'false acceptance')
            cache[key] = y,dict(**seal[arm],wire=wire,reply=tape.fingerprint(y),
                                 wins=ids[ok].tolist())
            physical += len(ids)
        replies[arm],records[arm] = cache[key]
    return replies,dict(seal=sha(body),physical=physical,calls=records)


def score(waves,selected,updates,changed):
    sets,totals,terminal,steps = {},{}, {},{}
    for a in alg.ALL:
        wins = [w['calls'][a]['wins'] for w in waves]
        sets[a] = {i for i in wins[-1] if i>=1536}
        terminal[a] = len(sets[a])
        totals[a] = sum(map(len,wins))
        steps[a] = [len(x) for x in wins]
    path = all(t['adaptive']['accepted'] for t in updates)
    diff = len(set(selected['adaptive'])-set(selected['blind']))
    dep = sets['adaptive'].difference(*(sets[a] for a in ('canonical','frozen','blind','passive')))
    return dict(total=totals,terminal=terminal,steps=steps,
                dependent=sorted(dep) if (path and diff and changed) else [],
                changed_members=diff,noncanonical=changed,
                pairs={a:[len(sets['adaptive']-v),len(v-sets['adaptive'])] for a,v in sets.items()})


@torch.no_grad()
def case(row,store,budget):
    judge = prev.Judge(row,store,budget)
    c,seed = judge.c,judge.seed
    zero = alg.zero(c)
    check(bank.fingerprints(alg.model(c,zero))==bank.fingerprints(c),'zero reset')
    initial = {a:zero for a in alg.ALL}
    g0 = {a:SEED for a in alg.ALL}
    hs = alg.subset(judge.u,SEED)
    q0 = cap.restore(c,hs,judge.x[SEED])
    qs0 = {a:q0 for a in alg.ALL}
    r0,w0 = wave_calls(judge,store,budget,0,g0,qs0)
    y0 = r0['adaptive']
    seed_data = alg.sites(c,hs,q0,y0)
    p1,learn1 = {},{}
    for a in alg.ALL:
        p1[a],learn1[a] = alg.update(a,c,initial[a],[],seed_data,hs,q0,y0)
    p1,f1 = transfer(store,seed,1,p1)

    # Only these 1024 candidates are exposed for adaptive acquisition.
    u1,x1 = alg.subset(judge.u,POOL),judge.x[POOL]
    base = cap.restore(c,u1,x1)
    pool = alg.sites(c,u1,base)
    local = {a:alg.rank(pool,p1[a],a) for a in alg.ALL}
    ids = {a:POOL[v] for a,v in local.items()}
    check(all(np.array_equal(ids[a],ids['adaptive']) for a in ('passive','frozen')),
          'changed matched control')
    q1 = questions(c,u1,x1,dict(p1,passive=zero),local)
    changed = int((~old.match(q1['adaptive'],q1['passive'])).sum())
    check(torch.equal(q1['adaptive'],q1['frozen']),'frozen first generation')
    r1,w1 = wave_calls(judge,store,budget,1,ids,q1)
    p2,learn2 = {},{}
    cache = {}
    for a in alg.ALL:
        key = (w1['calls'][a]['q'],w1['calls'][a]['ids'])
        if key not in cache:
            cache[key] = alg.sites(c,alg.subset(judge.u,ids[a]),q1[a],r1[a])
        p2[a],learn2[a] = alg.update(a,c,p1[a],[seed_data.data(len(SEED))],cache[key],
                                      alg.subset(u1,local[a]),q1[a],r1[a])
        check(learn1[a]['fits']+learn2[a]['fits']<=4,'fit cap')
    p2,f2 = transfer(store,seed,2,p2)
    check(np.array_equal(p2['frozen'],p1['adaptive']) and
          np.array_equal(p2['canonical'],zero),'rollback')

    # New rows only enter the controller here, after all second edits are frozen.
    g2 = {a:rest(v) for a,v in ids.items()}
    q2 = questions(c,judge.u,judge.x,p2,g2)
    _,w2 = wave_calls(judge,store,budget,2,g2,q2)
    waves,updates = [w0,w1,w2],[learn1,learn2]
    result = score(waves,ids,updates,changed)
    rec = judge.record
    rec.update(waves=waves,updates=updates,frames=[f1,f2],selected={a:v.tolist() for a,v in ids.items()},
               pool_sites=len(pool.i),score=result)
    return rec


def panel(cases):
    def count(field,a):
        return sum(r['score'][field][a] for r in cases)
    total = {a:count('total',a) for a in alg.ALL}
    terminal = {a:count('terminal',a) for a in alg.ALL}
    best = max(alg.ALL[1:],key=total.get)
    signal = max(0,total['adaptive']-max(total[k] for k in alg.KNOCK))
    dep = sum(len(r['score']['dependent']) for r in cases)
    valid = (terminal['adaptive']-terminal['canonical']>=16 and
             terminal['adaptive']-terminal['frozen']>=8 and dep>=2)
    return dict(total=total,terminal=terminal,best=best,signal=signal,valid=valid,dependent=dep,
                physical=sum(w['physical'] for r in cases for w in r['waves']),
                query_bytes=10240*256,reply_bytes=10240*16*cases[0]['width'],
                frames=sum(f['frames'] for r in cases for f in r['frames']),
                fits={a:sum(u[a]['fits'] for r in cases for u in r['updates']) for a in alg.ALL})
