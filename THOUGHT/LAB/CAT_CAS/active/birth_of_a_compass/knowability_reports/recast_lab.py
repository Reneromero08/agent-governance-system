"""Apply a single portable sparse overlay, guarding known and later unopened inputs.

FRAME: readout
OFF-FRAME: exact repair of an observed batch after local CatOS precision export
CARRIER: catalytic_tape
REPRO: bash recast.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a false equivalence between failed repairs into a reusable experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical software regression, known inputs, no installed edits
"""
from copy import deepcopy
import json
import struct
import numpy as np
import torch

import recast as alg
import faultline_lab as old
from faultline_lab import bank,HERE,LAB,previous,check,sha,encode,move,HoloDriveV5
from faultline import Reducer,explore,CAP,N

FILE = HERE/'recast.holo'
NONCE = b'compass-102-demo'
PARENT = '91a144e8a52399e67263fddc7d60fe43b35e5ad3bf49f520546a56905c5f688b'
PANELS = {'ordinary-recast-271102':('ordinary',4,list(range(271102,277102,1000))),
          'analytic-recast-277102':('analytic',7,list(range(277102,283102,1000)))}


def program():
    assert sha(old.FILE.read_bytes())==PARENT
    disk,_ = HoloDriveV5.mount(old.FILE,master_nonce=old.NONCE,full_audit=True)
    try:
        stamps = json.loads(disk.get_slot('recoup','practice'))['receipts']
        def decode(name):
            wire = disk.get_slot('recoup',name)
            stamp = stamps[name]
            assert sha(wire)==stamp['wire'] and move(wire)[1]==stamp['loan']
            a = old.channel.make_j_frame(stamp['key'])
            z = np.frombuffer(wire,dtype='<f8').reshape(2,32)@a.T
            assert abs(z-np.rint(z)).max()<.01
            body = np.rint(z).astype('<u4').tobytes()
            assert sha(body)==stamp['body']
            return json.loads(body.rstrip(b'\0'))
        branch,law = decode('branch'),decode('learn')
        assert list(old.alg.RULES[branch['rule']])==branch['test']
        return [branch['rule'],law]
    finally:
        disk.close()


def assay(route,work,s,ids,prog,control=False):
    terms,records,marks,info = [],[],[],[]
    for j in ids:
        w,end = work[j]
        q = old.Terminal(route,w,end,control)
        trace = explore(q,w,route.k,s,j,'learn',Reducer(prog[0]),prog[1],CAP)
        old.certify(trace,q)
        if control:
            assert trace['opening'] is None
        record = dict(trace=trace,terminal=q.receipt())
        records.append(record)
        paired = [i for i,k in trace['asks'] if k==route.k and i not in (0,N)
                  and (i,0) in q.cache and q.cache[i,0]==q.cache[i,route.k]]
        selected = [0,N]
        x = trace['opening']
        if x is not None and x not in selected:
            selected.append(x)
        if paired:
            selected.append(paired[-1])
        for i in selected:
            mark = trace['witness'][1] if x==i and trace['witness'] else None
            marks.append(mark)
            info.append([j,i,mark])
            terms.append((w,end[0]+(end[1]-end[0])*(i/N),q.cache[i,0],q.cache[i,route.k]))
    w,u,a,b = [torch.from_numpy(np.array(x,dtype=np.float64)) for x in zip(*terms,strict=True)]
    batch = Batch(w/65536,u,a/65536,b/65536)
    return batch,marks,dict(jobs=records,rows=info,calls=sum(len(r['terminal']) for r in records))


class Batch:
    def __init__(self,w,u,a,b):
        self.w,self.u,self.a,self.b = w,u,a,b

    def __len__(self):
        return len(self.w)

    def run(self,m):
        z = m.step_forward(self.w,self.u)
        assert torch.equal(m.step_inverse(z,self.u),self.w)
        return z

    def evaluate(self,m):
        z = self.run(m)
        return alg.mask((z!=self.a).any(1).nonzero().flatten().tolist())

    def check(self,a,b):
        assert torch.equal(self.run(a),self.a) and torch.equal(self.run(b),self.b)
        return alg.mask((self.b!=self.a).any(1).nonzero().flatten().tolist())


class Overlay:
    def __init__(self,route,batch):
        self.batch,self.k,self.m = batch,route.k,deepcopy(route.b)
        self.entries,self.cache = [],{}
        self.original,self.promoted = [],[]
        self.layout = []
        offset = 0
        for name,t in self.m.state_dict().items():
            src = route.a.state_dict()[name].flatten().numpy()
            dst = t.flatten().numpy().copy()
            self.layout.append((t,offset,offset+t.numel()))
            self.original.extend(src)
            self.promoted.extend(dst)
            self.entries.extend((offset+np.flatnonzero(src!=dst)).tolist())
            offset += t.numel()
        assert len(self.entries)==self.k and offset<65536
        self.original = np.array(self.original,dtype='<f8')
        self.promoted = np.array(self.promoted,dtype='<f8')
        self.indices = np.array(self.entries)

    def query(self,choice):
        if choice not in self.cache:
            z = self.promoted.copy()
            used = self.indices[np.unpackbits(np.frombuffer(choice.to_bytes((self.k+7)//8,'little'),
                                  dtype=np.uint8),bitorder='little',count=self.k).astype(bool)]
            z[used] = self.original[used]
            for t,l,r in self.layout:
                t.copy_(torch.from_numpy(z[l:r]).view_as(t))
            self.cache[choice] = self.batch.evaluate(self.m)
        return self.cache[choice]

    def send(self,x):
        return struct.pack('<H',x.bit_count())+b''.join(struct.pack('<Hd',i,float(self.original[i]))
                       for i in (self.entries[j] for j in alg.bits(x)))


def apply(b,body):
    n, = struct.unpack_from('<H',body)
    assert len(body)==2+10*n
    out = deepcopy(b)
    flat = torch.cat([t.flatten() for t in out.state_dict().values()])
    prev = -1
    for i,v in struct.iter_unpack('<Hd',body[2:]):
        assert prev<i<len(flat) and np.isfinite(v) and flat[i].item()!=v
        assert flat[i].item()==float(np.float32(v))
        flat[i] = v
        prev = i
    offset = 0
    for t in out.state_dict().values():
        t.copy_(flat[offset:offset+t.numel()].view_as(t))
        offset += t.numel()
    return out


def packet(store,s,outcomes,oracle):
    # One append-only V5 generation carries all separately charged overlays.
    pieces,receipts = [],{}
    for name,r in outcomes.items():
        raw = oracle.send(int(r['solution'],16))
        restored,loan = move(raw)
        pieces.append(restored)
        receipts[name] = dict(size=len(raw),sha=sha(raw),loan=loan)
    got = store.slot('patches'+str(s),b''.join(pieces))
    offset = 0
    payloads = {}
    for name,r in receipts.items():
        buf = got[offset:offset+r['size']]
        assert sha(buf)==r['sha']
        payloads[name] = buf
        offset += r['size']
    assert offset==len(got)
    return payloads,receipts


def run_case(store,s,family,d,prog):
    work = old.jobs(s,12,d)
    w = torch.tensor([v[0] for v in work[:8]],dtype=torch.float64)/65536.
    u = torch.from_numpy(np.array([v[1][0] for v in work[:8]]))
    a,b,meta = store.capture(s,family,d,(w,[u]))
    route = old.Path(a,b)
    live,marks,visible = assay(route,work,s,range(8),prog)
    neg,_,control = assay(route,work,s,[0],prog,True)
    assert neg.check(a,a)==0
    control['search'] = alg.Search('learn',s,route.k,[None]*len(neg),
                                   lambda choice:neg.evaluate(a),prog[0]).run()
    assert control['search']['solution']=='0x0' and not control['search']['events']
    original = live.check(a,b)
    service = Overlay(route,live)
    assert apply(b,service.send(0)).state_dict().keys()==b.state_dict().keys()
    assert service.query(0)==original and service.query((1<<route.k)-1)==0
    outcomes = {m:alg.Search(m,s,route.k,marks,service.query,prog[0]).run() for m in alg.ARMS}
    result = outcomes['learn']
    pair = alg.retained(result)
    chosen = int(result['solution'],16)
    ablations = [service.query(chosen ^ (1<<result['events'][i]['entry'])) for i in pair]
    chain = len(pair)==2 and all(ablations) and chosen.bit_count()<route.k
    bodies,receipts = packet(store,s,outcomes,service)
    issued = dict(outcomes=outcomes,receipts=receipts,pair=pair,ablations=ablations,
                  responses={hex(k):v for k,v in service.cache.items()})
    seal = sha(store.slot('issued'+str(s),encode(issued)))
    receiver = bank.make_block(family,d)
    vault = bank.CatOSHoloV5Vault(FILE,'block'+str(s),NONCE)
    vault.cold_mount_into(receiver,generation=meta['deployed'])
    assert bank.fingerprints(receiver)==meta['recipient']
    models = {m:apply(receiver,p) for m,p in bodies.items()}
    assert all(live.evaluate(model)==0 for model in models.values())
    # No held-back assays before all interventions have been issued and checked.
    later,_,hidden = assay(route,work,s,range(8,12),prog)
    initial = later.check(a,b)
    fresh = {m:later.evaluate(model) for m,model in models.items()}
    assert fresh['full']==0
    common = sum(t['calls'] for t in (visible,hidden,control))+2*(len(live)+len(later)+len(neg))
    common += len(control['search']['paid'])*len(neg)
    calls = {m:common+len(live)*(1+len(v['paid'])+(len(pair) if m=='learn' else 0))+len(later)
             for m,v in outcomes.items()}
    print(s,'failures',original.bit_count(),'patch',chosen.bit_count(),'depth links',
          len(result['events']),'retained',chain,'held back misses',fresh['learn'].bit_count(),flush=True)
    return dict(seed=s,family=family,width=d,k=route.k,bank=meta,visible=visible,hidden=hidden,
                control=control,initial=original,holdout_initial=initial,held_back=fresh,chain=chain,
                issued=issued,seal=seal,calls=calls)


def summary(cases):
    def stats(m):
        ns = [int(c['issued']['outcomes'][m]['solution'],16).bit_count() for c in cases]
        return dict(entries=sum(ns),sizes=ns,calls=sum(c['calls'][m] for c in cases),
                    batches=max(len(c['issued']['outcomes'][m]['paid']) for c in cases),
                    bytes_max=2+10*max(ns),
                    fixed=sum((c['holdout_initial']&~c['held_back'][m]).bit_count() for c in cases),
                    broken=sum((c['held_back'][m]&~c['holdout_initial']).bit_count() for c in cases))
    methods = {m:stats(m) for m in alg.ARMS}
    chains = sum(c['chain'] for c in cases)
    failures = sum(c['initial'].bit_count() for c in cases)
    best = min(alg.ARMS[1:],key=lambda m:methods[m]['entries'])
    signal = max(0,min(methods[m]['entries'] for m in alg.KNOCK)-methods['learn']['entries'])
    return dict(methods=methods,best=best,chains=chains,failures=failures,
                valid=chains>=3 and failures>=12,signal=signal)
