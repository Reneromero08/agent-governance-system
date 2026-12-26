"""Learn a reread program by intervening on beliefs in locally generated replicas.

FRAME: readout
OFF-FRAME: predict which CatOS histories warrant paid reinterpretation
CARRIER: catalytic_tape
REPRO: bash reopen.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer a learned experiment for retracting prior beliefs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded CPU service and locally simulated teachers, no deployed change
"""
from dataclasses import dataclass

import numpy as np
import torch

import retrace as rt
import weft as wt
from weft import cap,tape
from recoup_bank import check,sha,encode

MATCHED = ('learn','twice','shuffle','rotate','withhold','conflict','opaque','uniform','full')
SEARCH = (*MATCHED,'unlimited')
ALL = (*SEARCH,'first','rollback')
KNOCK = ('twice','shuffle','rotate','withhold','rollback')
FIT = np.arange(1024)
VAL = np.arange(1024,1280)
NAMES = ['occupied','exact','visits','count','positive','violations']+[
    k+'_'+s for k in ('distance','projection','magnitude','slack','conflict','abs_slack')
    for s in ('min','max','mean','sum')]


def grow(x,y):
    # A breadth-first binary tree. An internal node holds (column, threshold)
    # and a leaf holds (-1, mean). All remaining packet words are zero.
    check(x.dtype==np.float32 and len(x)==len(y)>0 and np.isfinite(x).all(),'tree inputs')
    tree = np.zeros((64,2),dtype='<f4')
    def visit(i,rows):
        n = len(rows)
        t = y[rows].astype(float)
        tree[i] = (-1,t.mean())
        if i>=15 or n<32 or t.min()==t.max():
            return
        best,choice = 0.,None
        for j in range(x.shape[1]):
            a = x[rows,j]
            rank = np.argsort(a,kind='stable')
            v = a[rank]
            k = np.flatnonzero(v[:-1]<v[1:])+1
            k = k[(k>=16)&(k<=n-16)]
            if not len(k):
                continue
            left = np.cumsum(t[rank])[k-1]
            gain = (n*left-k*t.sum())**2/(n*k*(n-k))
            u = int(np.argmax(gain))
            if gain[u]>best:
                best = gain[u]
                choice = j,v[k[u]-1]
        if choice is not None:
            j,cut = choice
            tree[i] = choice
            sel = x[rows,j]<=cut
            visit(2*i+1,rows[sel])
            visit(2*i+2,rows[~sel])
    visit(0,np.arange(len(x)))
    return tree.tobytes()


def execute(raw,x):
    check(len(raw)==512,'tree length')
    tree = np.frombuffer(raw,'<f4').reshape(-1,2)
    rows = np.arange(len(x))
    node = np.zeros(len(x),int)
    for _ in range(4):
        col = tree[node,0].astype(int)
        right = x[rows,col]>tree[node,1]
        node = np.where(col<0,node,2*node+1+right)
    check((tree[node,0]==-1).all() and (node<31).all(),'invalid program')
    return tree[node,1]


def pieces(data,hist):
    # Stable order throughout, including empty gradient blocks.
    check(hist.sum()==len(data[1]),'site count')
    out = []
    pos = 0
    for n in hist:
        out.append(tuple(a[pos:pos+n] for a in data))
        pos += n
    return out


def interpret(c,u,q,y,model,ids):
    check(len(np.unique(ids))==len(ids) and ids.min()>=0 and ids.max()<1024,'read ids')
    h = wt.subset(u,ids)
    view = rt.trace(model,h,q[ids],y[ids])
    cost,cut = rt.bridge(view,view)
    good = np.flatnonzero(np.isfinite(cost))
    result = {int(i):None for i in ids}
    if len(good):
        states = np.where((np.arange(view[0].shape[1])<=cut[good,None])[:,:,None],
                          view[0][good],view[1][good])
        data,hist = rt.evidence(c,wt.subset(h,good),states)
        for j,s,batch in zip(good,states,pieces(data,hist),strict=True):
            result[int(ids[j])] = (sha(s.astype('<i8').tobytes()),int(cost[j]<0),batch)
    return result


def empty_sites(c,u,q):
    sites = wt.sites(c,wt.subset(u,FIT),q[FIT])
    return pieces((sites.g,sites.t,-np.ones(len(sites.t))),np.bincount(sites.i,minlength=1024))


def fp(slot):
    return None if slot is None else slot[0]


def features(ledger,empty,visits,p):
    m = p.astype(float)*(wt.ROOT/32767.)
    out = np.zeros((1024,len(NAMES)),np.float32)
    for i,slot in enumerate(ledger):
        occupied = slot is not None
        g,t,y = slot[2] if occupied else empty[i]
        z = g@m
        slack = y*(z-t)
        out[i,:6] = occupied,slot[1] if occupied else 0,visits[i],len(t),(y>0).sum(),(slack<0).sum()
        if len(t):
            for j,v in enumerate((t,z,abs(z),slack,np.maximum(0.,-slack),abs(slack))):
                out[i,6+4*j:10+4*j] = v.min(),v.max(),v.mean(),v.sum()
    check(np.isfinite(out).all(),'cached features')
    return out


def select(kind,x,programs,seed,wave):
    if kind in ('full','unlimited'):
        return FIT
    if kind=='uniform':
        return np.random.default_rng(7000000+seed+wave).permutation(1024)[:512]
    if kind in ('conflict','opaque'):
        score = x[:,NAMES.index('conflict_max')]
        if kind=='opaque':
            return np.lexsort((FIT,-score,x[:,0]))[:512]
    else:
        key = 'first' if wave==1 or kind=='twice' else 'second'
        if kind=='shuffle':
            key = 'sham'+key
        score = execute(programs[key],x)
        if kind=='rotate':
            score = np.roll(score,512)
    return np.lexsort((FIT,-score))[:512]


def describe(ledger):
    return [fp(v) for v in ledger]


def transaction(ledger,selected,proposal,withhold):
    out = ledger.copy()
    for i in selected:
        if not withhold or ledger[i] is None:
            out[i] = proposal[i]
    chosen = set(selected)
    check(all(x is y for i,(x,y) in enumerate(zip(ledger,out,strict=True)) if i not in chosen),
          'unselected evidence')
    return out


@dataclass
class State:
    ledger: list
    visits: np.ndarray
    p: np.ndarray
    value: int


class Session:
    def __init__(self,c,u,q,y,transfer):
        self.c,self.u,self.q,self.y,self.transfer = c,u,q,y,transfer
        self.empty = empty_sites(c,u,q)
        self.hv = wt.subset(u,VAL)
        initial = State([None]*1024,np.zeros(1024,int),wt.zero(c),self.validate(c))
        self.start,self.initial = self.update(initial,'start',0,FIT)

    def validate(self,m):
        return int((tape.native(m,self.hv,self.q[VAL])==self.y[VAL]).all(1).sum())

    def ask(self,state,ids):
        return interpret(self.c,self.u,self.q,self.y,wt.model(self.c,state.p),ids)

    def table(self,state):
        return features(state.ledger,self.empty,state.visits,state.p)

    def update(self,state,kind,wave,ids,proposal=None):
        if proposal is None:
            proposal = self.ask(state,ids)
        trial = transaction(state.ledger,ids,proposal,kind=='withhold')
        data = [slot[2] for slot in trial if slot is not None]
        check(bool(data),'empty fit')
        p = wt.fit(data,'adaptive')
        restored,frame = self.transfer(kind,wave,p)
        check(np.array_equal(restored,p),'changed weights')
        score = self.validate(wt.model(self.c,restored))
        ok = score>state.value
        rec = dict(previous=state.value,quality=score,accepted=ok,frame=frame,
                   read=ids.tolist(),proposed=[fp(proposal[i]) for i in ids],
                   ledger=sha(encode(describe(trial))),labels=sum(len(t) for _,t,_ in data),
                   evidence=[sha(np.concatenate(v).tobytes()) for v in zip(*data,strict=True)])
        if not ok:
            return state,rec
        counts = state.visits.copy()
        if wave:
            counts[ids] += 1
        return State(trial,counts,restored,score),rec

    def search(self,seed,programs):
        logs,packets = {},{}
        for kind in SEARCH:
            state = self.start
            log = []
            history = [wt.zero(self.c)]
            if self.initial['accepted']:
                history.append(state.p)
                for wave in range(1,2 if kind=='full' else 3):
                    x = self.table(state)
                    ids = select(kind,x,programs,seed,wave)
                    next_state,r = self.update(state,kind,wave,ids)
                    r['features'] = sha(x.tobytes())
                    if kind=='learn' and wave==2:
                        r['first_only'] = select('twice',x,programs,seed,wave).tolist()
                    log.append(r)
                    if not r['accepted']:
                        check(next_state is state,'failed rollback')
                        break
                    state = next_state
                    history.append(state.p)
            logs[kind] = log
            packets[kind] = state.p
            if kind=='learn':
                packets['rollback'] = history[max(0,len(history)-2)]
        packets['first'] = self.start.p
        return logs,packets


def path_digests(model,u,q):
    states = tape.trajectory(model,wt.subset(u,FIT),q[FIT])
    true = np.stack([tape.tape(s) for s in states],axis=1).astype('<i8')
    return [sha(s.tobytes()) for s in true]


def consequences(real,session,state):
    # Only the private local replica can supply path truth at training time.
    replacement = session.ask(state,FIT)
    def loss(i,v):
        return 1 if v is None else 2*int(v[0]!=real[i])
    y = np.array([loss(i,v)-loss(i,replacement[i]) for i,v in enumerate(state.ledger)],dtype=int)
    return session.table(state),y,replacement
