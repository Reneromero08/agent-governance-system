"""Independent state reconstruction and exact terminal check on the stored experiment.

FRAME: readout
OFF-FRAME: isolate a numerical change on local CatOS model handoff
CARRIER: catalytic_tape
REPRO: bash audit_faultline.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn failed invariants into reusable experiment programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software fidelity under a terminal-only test interface, no installed changes
"""
from copy import deepcopy
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys
import numpy as np
import torch

from audit_afterimage import author,run,digest,HoloDriveV5,HOME

OLD,NEW = HOME/'resound.holo', HOME/'faultline.holo'
N,LIMIT = 2**30,3456
NAMES = ['learn','early','shuffle','constant','remove','rollback','cold','d1','d12','d16',
         'd20','d24','d30','scale','right16','random']


def read(k):
    return json.loads((HOME/f'faultline_{k}.json').read_bytes())


def compact(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()


def disk_for(practice,g=None):
    return HoloDriveV5.mount(OLD if practice else NEW,master_nonce=(
        b'compass-100-demo' if practice else b'compass-101-demo'),generation=g,full_audit=True)[0]


class Replay:
    def __init__(self,row,mode,d,practice):
        self.d = d
        self.seed = row['seed']
        bank = row['bank']
        assert bank['deployed']==bank['prior']+1
        def load(role,tag):
            disk = disk_for(practice,bank[role])
            try:
                name = 'block'+str(self.seed)
                assert json.loads(disk.get_slot(name,'origin'))==bank['prior']
                a = disk.load_state_dict_numpy(name,verify=True,zero_copy=False)
                m = author(dict(width=d,family=mode))
                p = {k:torch.from_numpy(v.copy()).double() for k,v in a.items()}
                m.load_state_dict(p,strict=True)
                assert {k:digest(v.numpy()) for k,v in p.items()}==bank[tag]
                return m
            finally:
                disk.close()
        a,b = load('prior','source'),load('deployed','recipient')
        self.models = {0:a}
        self.changed = []
        for name,x in a.state_dict().items():
            y = b.state_dict()[name]
            assert torch.equal(x.float().double(),y)
            for i,(s,t) in enumerate(zip(x.reshape(-1).tolist(),y.reshape(-1).tolist(),strict=True)):
                if s!=t:
                    self.changed.append([name,i,s,t])
        self.k = len(self.changed)
        assert self.k==row['k']
        self.models[self.k] = b
        n = 2 if practice else 24
        rng = np.random.default_rng(7010000+self.seed)
        self.tapes = rng.integers(-2048,2049,(n,2*d))
        self.ends = rng.standard_normal((n,2,3))*3.

    def version(self,j):
        # Each checkpoint is constructed from the initial model, independently
        # of its predecessor. No incremental cursor or live search service.
        if j not in self.models:
            m = deepcopy(self.models[0])
            states = {k:v.numpy().copy(order='C') for k,v in m.state_dict().items()}
            for name,i,lo,hi in self.changed[:j]:
                assert states[name].flat[i]==lo
                states[name].flat[i] = hi
            m.load_state_dict({k:torch.from_numpy(v) for k,v in states.items()})
            self.models[j] = m
        return self.models[j]

    def answers(self,job,records,control=False):
        u,v = self.ends[job]
        w = self.tapes[job:job+1]
        out = {}
        for i,j,y in records:
            assert 0<=i<=N and 0<=j<=self.k and (i,j) not in out
            h = (torch.from_numpy((u+(v-u)*(i/N))[None,:]),)
            m = self.version(0 if control else j)
            z = run(m,h,w,False)
            assert z[0].tolist()==y,(self.seed,job,i,j)
            assert np.array_equal(run(m,h,z,True),w)
            out[i,j] = y
        return out

    def validate(self,job,t,answers):
        seen = set(map(tuple,t['asks']))
        assert len(seen)==len(t['asks'])<=64 and seen<=answers.keys()
        cross = [i for i,j in t['asks'] if j==self.k and (i,0) in seen
                 and answers[i,0]!=answers[i,j]]
        assert t['opening']==(cross[0] if cross else None)
        assert t['corner']==bool(cross and cross[0] in (0,N))
        if t['witness'] is None:
            return False
        x,j = t['witness']
        assert x==cross[0] and (x,j) in seen and (x,j+1) in seen
        assert answers[x,j]!=answers[x,j+1]
        assert t['entry']==self.changed[j]
        before,after = (self.version(k).state_dict() for k in (j,j+1))
        assert sum(torch.count_nonzero(v-after[n]).item() for n,v in before.items())==1
        return True


def select(rule,triple):
    if rule<2:
        return rule
    # Independent decoder for the two opcodes and the 60 comparison programs.
    index = rule-2
    positive = index%2
    less = (index//2)%2
    a,b = [(0,1),(1,2),(0,2)][(index//4)%3]
    def projection(v):
        return [v[0],v[-1],sum(v),sum(z*z for z in v),v][index//12]
    p,q = projection(triple[a]),projection(triple[b])
    return positive if (p<q if less else p==q) else 1-positive


def lessons(events):
    rule = 0
    pool = list(range(62))
    for event in events:
        assert event['before']==rule
        triple = event['triple']
        assert triple[0]!=triple[-1]
        pool = [k for k in pool if triple[select(k,triple)]!=triple[select(k,triple)+1]]
        assert rule not in pool and 51 in pool and event['remaining']==len(pool)
        rule = pool[0]
        assert event['after']==rule
    return rule


def delay(law,f):
    return min(30,max(1,law[2]+law[1]*f[law[0]]))


def training(disk,t):
    seal = t['seal']
    raw = disk.get_slot('recoup','practice')
    assert sha256(raw).hexdigest()==seal and raw==compact({k:v for k,v in t.items() if k!='seal'})
    rule = lessons(t['lessons'])
    programs = {}
    for name in ('branch','learn','constant','shuffle'):
        slot = disk.get_slot('recoup',name)
        stamp = t['receipts'][name]
        assert sha256(slot).hexdigest()==stamp['wire'] and len(slot)==512
        loan = np.random.default_rng([4701,512]).integers(0,256,512,dtype=np.uint8)
        assert digest(loan)==stamp['loan']['pre_hash']==stamp['loan']['post_hash']
        q = np.linalg.qr(np.random.default_rng(stamp['key']).standard_normal((32,32)))[0]
        a = np.frombuffer(slot,dtype='<f8').reshape(2,32)@q.T
        assert abs(a-np.rint(a)).max()<.01
        body = np.rint(a).astype('<u4').tobytes()
        assert sha256(body).hexdigest()==stamp['body'] and len(body)==256
        programs[name] = json.loads(body.rstrip(b'\0'))
    assert programs['branch']['rule']==rule
    pairs = []
    count = 0
    for i,row in enumerate(t['rows']):
        s,j = 251100+1000*(i//2),i%2
        assert (s,j)==(row['seed'],row['job'])
        if j==0:
            env = Replay(row,'ordinary',4,True)
        trace = row['trace']
        answers = env.answers(j,row['terminal'])
        env.validate(j,trace,answers)
        assert len(answers)==len(trace['asks'])
        count += len(answers)
        if trace['depth']:
            pairs.append((trace['depth'],trace['features']))
    assert len(t['rows'])==8 and count==t['calls']<=512
    for name in ['learn','constant','shuffle']:
        ds = [v[0] for v in pairs]
        if name=='shuffle':
            ds = ds[1:]+ds[:1]
        opts = [(0,0,z) for z in range(1,31)]
        if name!='constant':
            opts.extend(product(range(3),(-1,1,-2,2),range(-16,49)))
        penalties = []
        for opt in opts:
            rem = [d-delay(opt,p[1]) for d,p in zip(ds,pairs,strict=True)]
            penalties.append(sum(x if x>=0 else 8 for x in rem))
        law = list(opts[penalties.index(min(penalties))])
        assert t['programs'][name]==[rule,law] and programs[name]==law
        assert t['schedules'][name]['loss']==min(penalties)
    return rule


def analyze(env,j,answers,t):
    def value(i,k):
        return answers[i,k]
    s = env.seed
    peak = max(abs(int(x)) for x in env.tapes[j])
    ends = value(0,0),value(N,0)
    f = [peak.bit_length(),max(abs(v) for e in ends for v in e).bit_length(),
         max(abs(a-b) for a,b in zip(*ends,strict=True)).bit_length()]
    assert f==t['features']
    result = dict(seed=s,job=j,initial=sum(ends[0])!=sum(ends[1]),
                  visual=ends[0]!=ends[1],passing=not t['corner'],found=False)
    if t['opening'] is None:
        return result
    x = t['opening']
    a,b = value(x,0),value(x,env.k)
    result.update(found=True,full_change=sum(a)!=sum(b),depth=t['depth'])
    if t['witness'] is None:
        return result
    k = t['witness'][1]
    l,r = value(x,k),value(x,k+1)
    result.update(point=x,ordinal=k,entry=t['entry'],original=a,deployed=b,prior=l,next=r,
                  same_transition=a==l and r==b,
                  changed=[i for i,(v,w) in enumerate(zip(l,r,strict=True)) if v!=w])
    return result


def verify_panel(key,gl,p,t,disk,rule):
    first = int(key.split('-')[-1])
    mode,d = ('euler',6) if first==261101 else ('analytic',5)
    assert [c['seed'] for c in p['cases']]==list(range(first,first+4000,1000))
    assert lessons(p['cold_lessons'])>=0
    counts = {a:0 for a in NAMES}
    costs = {a:t['calls'] if a in NAMES[:5] else 0 for a in NAMES}
    attempted = counts.copy()
    chains,reverse,detail = [],[],[]
    service,controls,deferred,corner = 0,0,0,0
    for c in p['cases']:
        assert (c['family'],c['width'])==(mode,d)
        raw = disk.get_slot('recoup','cases'+str(c['seed']))
        assert sha256(raw).hexdigest()==c['seal'] and raw==compact({k:v for k,v in c.items() if k!='seal'})
        env = Replay(c,mode,d,False)
        ctrl = c['control']
        fixed = env.answers(0,ctrl['terminal'],True)
        controls += len(fixed)
        assert not env.validate(0,ctrl['trace'],fixed) and ctrl['trace']['opening'] is None
        assert [r['job'] for r in c['rows']]==list(range(24))
        for j,row in enumerate(c['rows']):
            answers = env.answers(j,row['terminal'])
            service += len(answers)
            tr = row['traces']
            assert set(tr)=={k for k in NAMES if costs[k]<LIMIT}
            union,hit = set(),{}
            for name,v in tr.items():
                assert v['job']==j
                attempted[name] += 1
                assert 0<len(v['asks'])<=min(64,LIMIT-costs[name])
                costs[name] += len(v['asks'])
                fixed_corners = [[i,k] for i in (0,N) for k in (0,env.k)]
                m = min(4,len(v['asks']))
                assert v['asks'][:m]==fixed_corners[:m]
                hit[name] = env.validate(j,v,answers)
                counts[name] += int(hit[name])
                union.update(map(tuple,v['asks']))
            assert union==answers.keys()
            if 'learn' not in tr:
                continue
            v = tr['learn']
            assert v['rule']==rule==v['end_rule']
            if len(v['asks'])>=4:
                data = analyze(env,j,answers,v)
                assert v['first']==delay(t['programs']['learn'][1],v['features'])
                detail.append(data)
            deferred += v['skipped']
            corner += int(v['corner'])
            if 'remove' in tr:
                if hit['learn'] and all(v['cuts']) and not v['corner'] and not hit['remove']:
                    chains.append([env.seed,j])
                if hit['remove'] and not hit['learn']:
                    reverse.append([env.seed,j])
        print(env.seed,service,counts['learn'],'verified',flush=True)
    assert p['charges']==costs and p['attempted']==attempted and counts==p['totals']
    assert chains==p['chains'] and reverse==p['reverse']
    assert gl['valid']==p['valid']==bool(len(chains)>=12 and deferred and t['lessons']
                                               and t['schedules']['learn']['support'])
    assert gl['signal']==p['signal']==max(0,counts['learn']-max(counts[k] for k in
                                  ['early','shuffle','remove','rollback','cold']))
    top = max(NAMES[1:],key=counts.get)
    assert p['best']==top and gl['baseline']['value']==counts[top] and gl['candidate']['value']==counts['learn']
    for which,method in [('candidate','learn'),('baseline',top)]:
        cc = gl[which]['costs']
        assert cc['jobs']==attempted[method] and cc['terminal evaluations']==costs[method]
        assert cc['practice calls']==(t['calls'] if method in NAMES[:5] else 0)
    assert sum('entry' in r for r in detail)==counts['learn']
    return dict(sessions=detail,service=service,controls=controls,skipped=deferred,
                corners=corner,chains=chains,reverse=reverse)


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('record','verify')
    t,records,gl,ledger = (read(k) for k in ('training','records','gate','ledger'))
    assert ledger['arms']==NAMES and ledger['practice']==list(range(251100,255100,1000))
    assert sha256(NEW.read_bytes()).hexdigest()==records['archive']
    assert sha256(OLD.read_bytes()).hexdigest()==ledger['seal'][str(OLD.relative_to(HOME.parents[3]))]
    assert gl['plan_sha256']==ledger['seal']['_research/gates/compass-counterfactual/101.plan.json']
    assert list(gl['rows'])==list(records['panels'])==['euler-faultline-261101','analytic-faultline-265101']
    disk = disk_for(False)
    try:
        rule = training(disk,t)
        verified = {key:verify_panel(key,gl['rows'][key],p,t,disk,rule)
                    for key,p in records['panels'].items()}
    finally:
        disk.close()
    body = compact(dict(rule=rule,panels=verified))+b'\n'
    out = HOME/'faultline_audit.json'
    if mode=='record':
        with out.open('xb') as f:
            f.write(body)
    assert out.read_bytes()==body
    print('Checked all terminal receipts, inverses, scalar interventions, programs and charges.')


if __name__=='__main__':
    main(sys.argv[1])
