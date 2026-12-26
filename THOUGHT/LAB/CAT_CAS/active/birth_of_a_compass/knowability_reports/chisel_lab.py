"""Three shared attempts, observer-only design and a sealed fourth question per arm.

FRAME: readout
OFF-FRAME: certify a fresh return using three observed inverse constraints
CARRIER: catalytic_tape
REPRO: bash chisel.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn contradictory inverse measurements into executable test programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: native CPU software, forward recontact and local instrument edits, no hardware claim
"""
from collections import Counter
import numpy as np
import torch

import chisel as alg
import replant_lab as prev
from replant_lab import HERE,LAB,old,bank,check,sha,encode,cap,tape,previous
from _lib.evidence.compass import move

FILE = HERE/'chisel.holo'
NONCE = b'compass-095-demo'
MANIFEST = [
    *((s,'transfer','euler',7,10,1024,1048576) for s in (211095,212095,213095,214095)),
    *((s,'transfer','analytic',6,6,1024,524288) for s in (215095,216095,217095,218095))
]


class Budget:
    def __init__(self,plan):
        self.plan = plan
        self.receipts = {}
        self.validate(MANIFEST)
        check((alg.SLOTS,alg.ROUNDS,len(set(alg.ALL)),len(alg.ALL))==(12,3,10,10),'work caps')
        check(plan['holdouts']==['euler-chisel-211095','analytic-chisel-215095'],'panels')
        check([plan['caps'][k] for k in ('target tapes','live forward rows','initial sibling maps',
              'additional maps per unresolved row','program bytes per unresolved row')]==
              [4096,16384,12,36,256] and plan['trial_limit']==1,'caps')

    @staticmethod
    def validate(rows):
        check(len(rows)==8,'wrong count')
        for i,row in enumerate(rows,211):
            shape = ('euler',7,10,1024,2**20) if i<215 else ('analytic',6,6,1024,2**19)
            check(row==(1000*i+95,'transfer',*shape),'invalid manifest')

    def draw(self,row):
        i = len(self.receipts)
        check(i<8 and MANIFEST[i]==row and row[0] not in self.receipts,'capture dispatch')
        if i:
            self.complete()
        self.row = row
        self.out = dict(siblings=[],calls={},searches=[])
        self.receipts[row[0]] = self.out
        self.indices = {'start':np.arange(row[5])}

    def sibling(self,seed,k):
        check(seed==self.row[0] and k==len(self.out['siblings'])+1 and k<=48,'sibling dispatch')
        check(k<=12 or 'third' in self.out['calls'],'wide before prefix')
        self.out['siblings'].append(k)

    def search(self,name):
        check(name in alg.ADAPT and name not in self.out['searches'] and
              'third' in self.out['calls'],'search dispatch')
        self.out['searches'].append(name)

    def ask(self,seed,name,ids):
        check(seed==self.row[0] and name not in self.out['calls'],'duplicate query')
        check(name in ('start','signed','third') or (name in alg.ALL and len(self.out['siblings'])==48
              and len(self.out['searches'])==len(alg.ADAPT)),'arm')
        if name=='third':
            check(len(self.out['siblings'])==12,'third before siblings')
        key = 'fourth' if name in alg.ALL else name
        check(key in self.indices and np.array_equal(ids,self.indices[key]),'question dispatch')
        self.out['calls'][name] = len(ids)

    def complete(self):
        check(set(self.out['calls'])=={'start','signed','third',*alg.ALL} and
              len(self.out['siblings'])==48 and self.out['searches']==list(alg.ADAPT),'unfinished batch')


def frames(plans,seed,store):
    data = np.zeros((len(plans),32),dtype='<u4')
    for i,p in enumerate(plans):
        data[i,:2] = p['root'],p['depth']
        for s,record in enumerate(p['steps'][:p['depth']]):
            j,k,v = record['edit']
            off = 2+4*s
            data[i,off:off+2] = j,k
            data[i,off+2:off+4] = np.asarray([v],dtype='<f8').view('<u4')
    a,b = [previous.channel.make_j_frame(seed+k) for k in (2,3)]
    sent = previous.channel.cap_j_vector(torch.from_numpy(data.astype(float)@a)).numpy()
    check(sent.nbytes==256*len(plans),'program length')
    body,receipt = move(sent.astype('<f8').tobytes())
    wire = store.slot('chisel'+str(seed),body)
    decode = np.frombuffer(wire,dtype='<f8').reshape(-1,32)@(a.T@b)@b.T
    check(np.max(np.abs(data-decode))<.001,'program frame')
    return np.rint(decode).astype('<u4'),dict(bytes=len(body),sha=sha(wire),loan=receipt)


def reconstruct(data,mats,points):
    n,_,l,d,_ = mats.shape
    base = mats[np.arange(n),data[:,0]]
    bias = np.zeros((n,l,d))
    for i,a in enumerate(data):
        check(a[1]<=3,'depth')
        for s in range(int(a[1])):
            f = 2+4*s
            j,k = a[f:f+2]
            delta = a[f+2:f+4].view('<f8')[0]
            check(0<abs(delta)<1 and bias[i,j,k]==0,'unreadable edit')
            bias[i,j,k] = delta
    result = alg.run(base,bias,points)
    check(np.array_equal(alg.run(base,bias,result,True),points),'policy undo')
    return result[:,0]


def matrices(model,h):
    return np.stack([v.numpy() for v in tape.coefficients(model,h)],axis=1)


def invert(m,points):
    bias = np.zeros((len(m),m.shape[1],m.shape[-1]))
    out = alg.run(m,bias,points)
    check(np.array_equal(alg.run(m,bias,out,True),points),'map inverse')
    return out


def cloud(c,b,h,seed,reg,points):
    blocks = [matrices(c,h)]
    blocks.extend(matrices(prev.sibling(c,b,seed,k),h) for k in range(1,13))
    answers = np.stack([invert(m,points) for m in blocks],axis=1)
    for i,j in enumerate((0,2,3)):
        check(np.array_equal(answers[:,0,i],reg[:,j,0]),'canonical input')
        check(np.array_equal(answers[:,1:,i],reg[:,4+i]),'sibling input')
    return np.stack(blocks,axis=1),answers


def dependent(program):
    steps = program['steps'][:program['depth']]
    for a,b in zip(steps,steps[1:]):
        if (a['used'] and b['used'] and a['after']!=a['law']['k'] and a['law']!=b['law']):
            return True
    return False


def propose(c,b,h,seed,reg,points,known,store,budget):
    mats,initial = cloud(c,b,h,seed,reg,points)
    ix = np.arange(len(reg))
    proposals = dict(branch=reg[:,7,0],initial=initial[ix,alg.election(initial,known),0])
    costs,logs = {},{}
    for kind in alg.ADAPT:
        budget.search(kind)
        guess,plans,pool = alg.grow(mats,points,known,initial,kind)
        proposals[kind] = guess
        logs[kind] = plans
        cost = [len(p['steps'])*alg.SLOTS for p in plans]
        check(max(cost)<=36,'search budget')
        costs[kind] = sum(cost)
        if kind=='learned':
            data,receipt = frames(plans,seed,store)
            decoded = reconstruct(data,mats,points)
            check(np.array_equal(decoded,guess),'remounted candidate')
            proposals[kind] = decoded
            generated = pool[:,13:,0].copy()
    wide = [initial]
    for k in range(13,49):
        budget.sibling(seed,k)
        m = matrices(prev.sibling(c,b,seed,k),h)
        wide.append(invert(m,points)[:,None])
    all_maps = np.concatenate(wide,axis=1)
    proposals['wide'] = all_maps[ix,alg.election(all_maps,known),0]
    costs['wide'] = 36*len(ix)
    return proposals,logs,initial,generated,costs,receipt


def prepare(row,store,prior,budget):
    judge,idx,raw,_ = prev.prefix(row,store,prior,budget)
    third = prev.alg.analytic(raw,raw[:,7,0])['closest']
    reply,ok = judge.challenge(('third',),idx,torch.from_numpy(third).double()/65536)
    ids = idx[~ok]
    check(len(ids)>0,'no fourth attempts')
    budget.indices['fourth'] = ids
    reg = raw[~ok]
    h = tuple(a[ids] for a in judge.u)
    known = np.stack([reg[:,0,0],reg[:,1,0],third[~ok]],axis=1)
    y,v = [tape.native(judge.c,h,torch.from_numpy(reg[:,i,0]).double()/65536) for i in (2,3)]
    points = np.stack([tape.tape(t) for t in (judge.x[ids],y,v,reply[~ok])],axis=1)
    return judge,ids,reg,h,known,points


def case(row,store,prior,budget):
    judge,ids,reg,h,known,points = prepare(row,store,prior,budget)
    proposals,logs,initial,generated,costs,receipt = propose(
        judge.c,judge.b,h,row[0],reg,points,known,store,budget)
    # Seal all selected paths before a fourth reply or original can affect comparison.
    body = encode(dict(programs=logs['learned'],proposals={k:sha(x.tobytes()) for k,x in proposals.items()}))
    store.slot('choices'+str(row[0]),body)
    ok = {}
    for key in alg.ALL:
        question = torch.from_numpy(proposals[key]).double()/65536
        _,ok[key] = judge.challenge((key,),ids,question)
    truth = tape.tape(judge.w[ids])
    feasible = (initial[:,:,0]==truth[:,None]).all(2).any(1)
    novel = ok['learned']&~feasible
    chain = np.asarray([dependent(p) for p in logs['learned']])
    dep = novel&chain&~ok['static']&~ok['once']
    active = [s for p in logs['learned'] for s in p['steps']]
    def stats(p):
        return [len(p['steps']),p['depth'],p['root']]
    judge.record.update(fourth=ids.tolist(),counts={k:int(v.sum()) for k,v in ok.items()},
        programs=logs['learned'],alternatives={k:[stats(p) for p in ps] for k,ps in logs.items()
                                               if k!='learned'},positions=ids[novel].tolist(),
        dependent=ids[dep].tolist(),costs=costs,packet=receipt,seal=sha(body),
        diagnostic=dict(initial=int(feasible.sum()),steps=len(active),chains=int(chain.sum()),
            witnesses=sum('law' in s for s in active),preferred=sum(s['used'] for s in active),
            redirected=sum(s['pick']!=s['plain'] for s in active),
            matched=sum(s['used'] and bool(s['same_cut']) for s in active),
            quadratic=sum(any(b>=0 for a,b,c in s['law']['terms']) for s in active if 'law' in s),
            possible=int(((generated==truth[:,None]).all(2).any(1)&~feasible).sum())))
    return judge.record
