"""One question transported via a shared CAT_CHAT frame, scored on the complete return.

FRAME: readout
OFF-FRAME: identify the original tape batch within a declared finite model set
CARRIER: catalytic_tape
REPRO: bash redial.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 generate a separating experiment from compatible histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer contract, no deployment or general identifiability claim
"""
from collections import Counter
import json
import torch
import numpy as np

import afterimage_lab as capture
from afterimage_lab import HERE,LAB,previous,bank,check,sha
from recoup_bank import encode
import recoup_lab as tape
import recoup
import redial as policy

FILE = HERE/'redial.holo'
NONCE = b'compass-092-demo'
FRAME = 177092
MANIFEST = {'euler-recontact-151092':('euler',5,[151092,152092,153092,154092,155092,156092]),
            'analytic-recontact-161092':('analytic',6,[161092,162092,163092,164092,165092,166092])}


class Budget:
    def __init__(self,plan):
        self.caps = plan['caps']
        self.captures = set()
        self.authors = set()
        self.queries = set()
        self.live = set()
        self.validate(MANIFEST)
        check(list(MANIFEST)==plan['holdouts'],'panels')
        check((len(policy.METHODS),len(set(policy.METHODS)))==(8,8),'arms')
        check((policy.AUTHORS,policy.ROWS,policy.ROUNDS)==(8,64,8),'shape')
        check([self.caps[k] for k in ('source captures','candidate authors','simulated probe rows',
              'sender questions per case','frame bytes per question')]==[6,48,3072,1,256],'caps')

    @staticmethod
    def validate(items):
        expected = [(k,d,[1000*i+92 for i in range(first,first+6)])
                    for k,d,first in [('euler',5,151),('analytic',6,161)]]
        check(list(items.values())==expected,'role, dimension, cardinality or IDs')

    def charge(self,bag,item,allowed):
        check(allowed and item not in bag,'invalid or repeated dispatch '+str(item))
        bag.add(item)

    def draw(self,panel,seed):
        self.charge(self.captures,(panel,seed),seed in MANIFEST[panel][2])

    def model(self,panel,seed,i):
        self.charge(self.authors,(panel,seed,i),(panel,seed) in self.captures and i in range(8))

    def simulate(self,panel,seed,key,g,n):
        self.charge(self.queries,(panel,seed,key,g),key in policy.METHODS and n==64 and
                    g in range(8) and (panel,seed,7) in self.authors)

    def ask(self,panel,seed,key,i):
        self.charge(self.live,(panel,seed,key,i),(panel,seed,key,7) in self.queries and i in range(9))

    def finish(self):
        counts = [len(s) for s in (self.captures,self.authors,self.queries,self.live)]
        check(counts==[12,96,768,864],'incomplete cases')
        return dict(captures=counts[0],committee_members=counts[1],batches=counts[2],
                    simulated_probes=counts[2]*64,simulated_author_rows=counts[2]*64*8,
                    live_committee=768,live_outside=96)


def priority(w,prior):
    cursor = w['x']
    ops = tape.coefficients(w['c'],w['u'])
    count = np.zeros(64,dtype=int)
    for i in reversed(range(len(ops))):
        cursor,_,vals = tape.predict(cursor,ops,w['u'],i,i+1)
        leaf = recoup.contexts(vals,prior)
        count += ((leaf==1)|(leaf==2)).sum(axis=1)
    check(torch.equal(cursor,w['base']),'inconsistent canonical trace')
    return count


def authors(w,seed,panel,budget):
    c = w['c']
    r = capture.radius(c)
    rng = np.random.default_rng(seed+7000000)
    models,origins = [],[]
    for i in range(8):
        budget.model(panel,seed,i)
        model = c if i==0 else capture.move(c,r*rng.choice([-1.,1.],len(r)))
        check(capture.same_wire(model,w['b']),'different promoted tensors')
        origin = capture.restore(model,w['u'],w['x'])
        models.append(model)
        origins.append(tape.tape(origin))
    return models,np.stack(origins)


def answer(model,question,u):
    row,values = question
    x = torch.from_numpy(values.copy()[None,:]).double()/65536.
    return tape.tape(tape.native(model,[v[row:row+1] for v in u],x))[0]


def search(key,seed,panel,models,origins,u,importance,budget):
    def predict(g,questions):
        budget.simulate(panel,seed,key,g,len(questions))
        rows = [q[0] for q in questions]
        check(all(0<=i<64 for i in rows),'index')
        cond = [v[rows] for v in u]
        tapes = torch.from_numpy(np.stack([q[1] for q in questions])).double()/65536.
        return np.stack([tape.tape(tape.native(m,cond,tapes)) for m in models],axis=1)

    (index,ticks),plan = policy.synthesize(key,seed,origins,importance,predict)
    payload = [index,*ticks.tolist()]
    check(len(payload)<=32,'oversize')
    _,wire = previous.transport(payload,FRAME)
    check(len(bytes.fromhex(wire))==budget.caps['frame bytes per question'],'frame cost')
    return dict(wire=wire,**plan)


def decode(plan,origins):
    a,b = previous.channel.make_j_frame(FRAME),previous.channel.make_j_frame(FRAME+1)
    wire = np.frombuffer(bytes.fromhex(plan['wire']),dtype='<f8')
    data = np.rint(wire@(a.T@b)@b.T).astype(np.int64)
    row,ticks = policy.reconstruct(plan,origins)
    check(row==data[0] and np.array_equal(data[1:1+len(ticks)],ticks)
          and not data[1+len(ticks):].any(),'cold executable replay')
    return int(data[0]),data[1:1+len(ticks)].copy()


def predict_class(values,replies,origins):
    members = np.flatnonzero((values==replies).all(axis=1)).tolist()
    if not members:
        return 'absent',None
    if not np.all(origins[members]==origins[members[0]]):
        return 'unresolved',None
    return 'identified',members[0]


def judge(panel,seed,key,plan,world,models,origins,actual,original,budget):
    q = decode(plan,origins)
    table = np.array(plan['predictions'],dtype=np.int64)
    checks = []
    for i,m in enumerate(models):
        budget.ask(panel,seed,key,i)
        reply = answer(m,q,world['u'])
        check(np.array_equal(reply,table[i]),'batch vs standalone')
        status,j = predict_class(reply,table,origins)
        check(status!='absent','missing reply')
        if status=='identified':
            check(np.array_equal(origins[i],origins[j]),'wrong batch')
            checks.append(i)
    check(len(checks)==plan['grade'][0],'simulation does not match judge')
    budget.ask(panel,seed,key,8)
    outside = answer(actual,q,world['u'])
    label,selected = predict_class(outside,table,origins)
    if selected is not None:
        label = 'correct' if np.array_equal(original,origins[selected]) else 'false'
    return dict(certified=checks,outside=label,selected=selected,outside_reply=outside.tolist())


def case(panel,seed,store,prior,budget):
    mode,d,_ = MANIFEST[panel]
    budget.draw(panel,seed)
    world,same,meta = capture.origin(seed,mode,d,store)
    models,origins = authors(world,seed,panel,budget)
    importance = priority(world,prior)
    # The judge's original parameters, tapes and labels are never passed to synthesis.
    plans = {key:search(key,seed,panel,models,origins,world['u'],importance,budget)
             for key in policy.METHODS}
    raw = store.slot('redial-'+str(seed),encode(plans))
    restored = json.loads(raw)
    check(restored==plans,'lineage remount')
    actual = bank.make_block(mode,d)
    bank.CatOSHoloV5Vault(FILE,'block'+str(seed),NONCE).cold_mount_into(actual,generation=meta['prior'])
    original = capture.restore(actual,world['u'],world['x'])
    check(tape.fingerprint(original)==meta['source_tape'],'original')
    check(capture.same_wire(actual,world['b']),'outside precision mismatch')
    original = tape.tape(original)
    silent = same & np.any(origins!=origins[0],axis=(0,2))
    unique = len({x.tobytes() for x in origins})
    dummy = np.zeros((8,2*d),dtype=np.int64)
    zero = int(predict_class(dummy[0],dummy,origins)[0]=='identified')*8
    check(zero==(8 if unique==1 else 0),'silence')
    checks = {k:judge(panel,seed,k,p,world,models,origins,actual,original,budget)
              for k,p in restored.items()}
    meta.update(policy_hash=sha(raw),plans=restored,checks=checks,distinct=unique,
                silence=zero,agree=int(same.sum()),silent=np.flatnonzero(silent).tolist(),
                actual_extra=int(not any(np.array_equal(original,o) for o in origins)),
                tuples=[sha(o.tobytes()) for o in origins],priority=importance.tolist())
    return meta


def measure(rows):
    curves = {k:np.sum([m['plans'][k]['curve'] for m in rows],axis=0).tolist()
              for k in policy.METHODS}
    counts = {k:v[-1] for k,v in curves.items()}
    silence = sum(m['silence'] for m in rows)
    gained = [m['seed'] for m in rows if m['plans']['learned']['fresh'] and
              m['plans']['learned']['curve'][-1]>m['plans']['learned']['curve'][0]]
    hidden = sum(len(m['silent']) for m in rows)
    actual = {k:dict(Counter(m['checks'][k]['outside'] for m in rows)) for k in policy.METHODS}
    return dict(cases=rows,curves=curves,counts=counts,silence=silence,composite_gain=gained,
                best=max(policy.METHODS[1:],key=counts.get),silent_rows=hidden,open_world=actual,
                signal=max(0,counts['learned']-max(counts['fixed'],counts['shuffle'])),
                valid=bool(gained and hidden and counts['learned']-silence>=12))
