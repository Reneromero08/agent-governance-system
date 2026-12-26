"""Recheck stored precision interventions using mounted states and integer shear arithmetic.

FRAME: readout
OFF-FRAME: exact repair of an observed batch after local CatOS precision export
CARRIER: catalytic_tape
REPRO: bash audit_recast.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a false equivalence between failed repairs into a reusable experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical software regression, known inputs, no installed edits
"""
from copy import deepcopy
from hashlib import sha256
import json
import struct
import sys
import numpy as np
import torch
from audit_afterimage import author,run,digest,HoloDriveV5,HOME

FILE = HOME/'recast.holo'
NONCE = b'compass-102-demo'
ARMS = ['learn','cold','shuffle','remove','first','full','linear',
        'halves','halves_rev','ddmin','ddmin_rev','divide','divide_rev']


def read(k):
    return json.loads((HOME/f'recast_{k}.json').read_bytes())


def compact(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()


def load(c,role):
    bank = c['bank']
    disk,_ = HoloDriveV5.mount(FILE,master_nonce=NONCE,full_audit=True,generation=bank[role])
    try:
        key = 'block'+str(c['seed'])
        assert json.loads(disk.get_slot(key,'origin'))==bank['prior']
        raw = disk.load_state_dict_numpy(key,verify=True,zero_copy=False)
        m = author(c)
        m.load_state_dict({k:torch.from_numpy(v.copy()).double() for k,v in raw.items()})
        ref = bank['source' if role=='prior' else 'recipient']
        assert ref=={k:digest(v.numpy()) for k,v in m.state_dict().items()}
        return m
    finally:
        disk.close()


class Verify:
    def __init__(self,c):
        self.a,self.b = load(c,'prior'),load(c,'deployed')
        self.m = deepcopy(self.b)
        def flatten(m):
            return np.concatenate([v.numpy().ravel() for v in m.state_dict().values()])
        self.src,self.dst = flatten(self.a),flatten(self.b)
        assert np.array_equal(self.src.astype('f4'),self.dst)
        self.ids = np.flatnonzero(self.src!=self.dst)
        self.k = len(self.ids)
        assert self.k==c['k'] and c['bank']['deployed']==c['bank']['prior']+1
        self.total = (1<<self.k)-1
        rng = np.random.default_rng(7010000+c['seed'])
        self.w = rng.integers(-2048,2049,(12,2*c['width']))
        self.h = rng.standard_normal((12,2,3))*3

    def patch(self,x):
        assert 0<=x<=self.total
        data = self.dst.copy()
        for j in range(self.k):
            if x>>j & 1:
                i = self.ids[j]
                data[i] = self.src[i]
        start = 0
        for v in self.m.state_dict().values():
            stop = start+v.numel()
            v.copy_(torch.from_numpy(data[start:stop]).reshape(v.shape))
            start = stop
        return self.m

    def decode(self,body,x):
        n, = struct.unpack_from('<H',body)
        assert len(body)==2+10*n and n==x.bit_count()
        rows = list(struct.iter_unpack('<Hd',body[2:]))
        assert rows==[(int(i),float(self.src[i])) for j,i in enumerate(self.ids) if x>>j&1]

    def batch(self,record,start,count,negative=False):
        rows,answers,metadata = [],[],[]
        charge = 0
        assert len(record['jobs'])==count
        for j,item in enumerate(record['jobs'],start):
            t = item['trace']
            assert t['job']==j and t['rule']==t['end_rule']==27 and t['first']==23
            seen = {}
            assert len(item['terminal'])<=64
            assert t['asks']==[v[:2] for v in item['terminal']]
            for i,k,v in item['terminal']:
                assert (i,k) not in seen and 0<=i<=2**30 and 0<=k<=self.k
                choice = self.total if negative else self.total ^ ((1<<k)-1)
                a,b = self.h[j]
                context = torch.from_numpy((a+(b-a)*(i/2**30))[None,:])
                model = self.patch(choice)
                w = self.w[j:j+1]
                y = run(model,[context],w,False)
                assert y[0].tolist()==v and np.array_equal(run(model,[context],y,True),w)
                seen[i,k] = v
                charge += 1
            hits = [i for i,k in seen if k==self.k and seen[i,0]!=seen[i,k]]
            assert t['opening']==(hits[0] if hits else None)
            witness = t['witness']
            if witness:
                x,r = witness
                assert x==hits[0] and seen[x,r]!=seen[x,r+1]
            guard = [i for i,k in seen if k==self.k and 0<i<2**30 and seen[i,0]==seen[i,k]]
            keep = [0,2**30]+[i for i in hits[:1] if i not in (0,2**30)]+guard[-1:]
            for i in keep:
                metadata.append([j,i,witness[1] if witness and i==witness[0] else None])
                rows.append((self.w[j],a+(b-a)*(i/2**30)))
                answers.append(seen[i,0])
        assert record['rows']==metadata and charge==record['calls']
        w,h = map(np.array,zip(*rows,strict=True))
        return w,[torch.from_numpy(h)],np.array(answers)

    def failures(self,model,batch):
        w,h,a = batch
        y = run(model,h,w,False)
        assert np.array_equal(run(model,h,y,True),w)
        return sum(1<<int(i) for i in np.flatnonzero((y!=a).any(1)))


def verify_events(r,table,arm):
    paid = [int(k,16) for k in r['paid']]
    assert 2<=len(paid)<=128 and len(set(paid))==len(paid)
    assert int(r['solution'],16)==min((x for x in paid if not table[x]),key=int.bit_count)
    chain = []
    max_depth,depth = 0,0
    for i,e in enumerate(r['events']):
        b,c,d = [int(e[k],16) for k in ('base','context','domain')]
        j = 1<<e['entry']
        assert not b&d and not c&j and ((c|j)&d)==(c|j) and c.bit_count()<d.bit_count()
        assert {b,b|c,b|c|j,b|j,b|d}<=set(paid[:e['paid']])
        assert table[b] and table[b|c] and not table[b|c|j] and not table[b|d]
        assert e['conflict']==bool(table[b|j])
        assert e['promoted']==(e['conflict'] and arm!='remove')
        if e['parent'] is None:
            assert b==0
            depth = 0
        else:
            assert e['parent']==i-1
            p = r['events'][i-1]
            assert p['promoted'] and p['restart']==e['restart']
            assert int(p['context'],16)==d and b==int(p['base'],16)|(1<<p['entry'])
            flag = (1<<p['entry'])|j
            if e['promoted'] and not chain and (int(r['solution'],16)&flag)==flag:
                chain = [i-1,i]
        depth += int(e['promoted'])
        max_depth = max(max_depth,depth)
    return chain,max_depth


def check_loan(raw,receipt):
    n = len(raw)
    seed = np.random.default_rng([4701,n]).integers(0,256,n,dtype=np.uint8)
    assert digest(seed)==receipt['pre_hash']==receipt['post_hash']
    assert receipt['restored'] and receipt['borrowed_region']==[0,n]


def analyze(c,disk):
    env = Verify(c)
    live = env.batch(c['visible'],0,8)
    neg = env.batch(c['control'],0,1,True)
    assert env.failures(env.a,neg)==0
    control = c['control']['search']
    assert control['solution']=='0x0' and not control['events']
    assert control['paid']==[hex(env.total),'0x0']
    assert not env.failures(env.a,live) and c['initial']==env.failures(env.b,live)
    z = c['issued']
    sealed = disk.get_slot('recoup','issued'+str(c['seed']))
    assert compact(z)==sealed and sha256(sealed).hexdigest()==c['seal']
    raw = disk.get_slot('recoup','patches'+str(c['seed']))
    table = {int(x,16):y for x,y in z['responses'].items()}
    for x,y in table.items():
        assert env.failures(env.patch(x),live)==y
    hidden = env.batch(c['hidden'],8,4)
    assert not env.failures(env.a,hidden) and c['holdout_initial']==env.failures(env.b,hidden)
    n,h,u = len(live[0]),len(hidden[0]),len(neg[0])
    common = sum(c[t]['calls'] for t in ('visible','hidden','control'))+2*(n+h+u)+len(control['paid'])*u
    depths,sizes,seen = {},{},set()
    offset = 0
    for m in ARMS:
        r = z['outcomes'][m]
        seen.update(int(s,16) for s in r['paid'])
        assert r['paid'][:2]==[hex(env.total),'0x0']
        pair,depth = verify_events(r,table,m)
        x = int(r['solution'],16)
        sizes[m] = x.bit_count()
        if m=='learn':
            assert pair==z['pair']
            tests = [x^(1<<r['events'][i]['entry']) for i in pair]
            seen.update(tests)
            assert z['ablations']==[table[y] for y in tests]
            assert c['chain']==(len(pair)==2 and all(z['ablations']) and sizes[m]<env.k)
        if m in ARMS[:5]:
            restarts = {}
            for e in r['events']:
                k = e['restart']
                restarts[k] = restarts.get(k,0)+int(e['promoted'])
            depths[m] = list(restarts.values())
            assert max(depths[m],default=0)==depth
        assert c['calls'][m]==common+n*(1+len(r['paid'])+(len(pair) if m=='learn' else 0))+h
        stamp = z['receipts'][m]
        body = raw[offset:offset+stamp['size']]
        offset += len(body)
        assert len(body)==stamp['size'] and sha256(body).hexdigest()==stamp['sha']
        check_loan(body,stamp['loan'])
        env.decode(body,x)
        assert table[x]==0 and env.failures(env.patch(x),hidden)==c['held_back'][m]
    assert offset==len(raw) and seen==set(table)
    events = [e for e in z['outcomes']['learn']['events'] if e['promoted']]
    # Test a stronger equality post hoc on the same four logged corners.
    same = sum(table[b]==table[b|(1<<e['entry'])] for e in events for b in [int(e['base'],16)])
    return dict(seed=c['seed'],visible=n,fresh=h,initial=c['holdout_initial'].bit_count(),
                masks=len(table),sizes=sizes,pass_depths=depths,promotions=len(events),
                same_row_mask=same,dependent=c['chain'])


def panel(data,disk,row,first):
    cases = data['cases']
    assert [c['seed'] for c in cases]==list(range(first,first+6000,1000))
    checks = [analyze(c,disk) for c in cases]
    stats = {}
    for m in ARMS:
        sizes = [a['sizes'][m] for a in checks]
        stats[m] = dict(entries=sum(sizes),sizes=sizes,calls=sum(c['calls'][m] for c in cases),
            batches=max(len(c['issued']['outcomes'][m]['paid']) for c in cases),bytes_max=2+10*max(sizes),
            fixed=sum((c['holdout_initial']&~c['held_back'][m]).bit_count() for c in cases),
            broken=sum((c['held_back'][m]&~c['holdout_initial']).bit_count() for c in cases))
    failures = sum(c['initial'].bit_count() for c in cases)
    chains = sum(a['dependent'] for a in checks)
    valid = chains>=3 and failures>=12
    best = min(ARMS[1:],key=lambda m:stats[m]['entries'])
    signal = max(0,min(stats[m]['entries'] for m in ARMS[1:5])-stats['learn']['entries'])
    assert data['summary']==dict(methods=stats,best=best,chains=chains,failures=failures,valid=valid,signal=signal)
    assert row['valid']==valid and row['signal']==signal
    for tag,m in [('candidate','learn'),('baseline',best)]:
        assert row[tag]['value']==stats[m]['entries']
        cost = row[tag]['costs']
        assert cost['terminal calls']==stats[m]['calls']<=33000
        assert cost['patch bytes per sender']==stats[m]['bytes_max']<=10000
        assert cost['search batches per sender']==stats[m]['batches']<=128
    return checks


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('record','verify')
    data = read('records')
    assert sha256(FILE.read_bytes()).hexdigest()==data['archive']
    disk,_ = HoloDriveV5.mount(FILE,master_nonce=NONCE,full_audit=True)
    try:
        proof = data['operator']
        wire = disk.get_slot('recoup','operator')
        assert len(wire)==512 and sha256(wire).hexdigest()==proof['wire'] and proof['key']==1020000
        check_loan(wire,proof['loan'])
        q = np.linalg.qr(np.random.default_rng(1020000).standard_normal((32,32)))[0]
        vec = np.frombuffer(wire,'<f8').reshape(2,32)@q.T
        assert abs(vec-np.rint(vec)).max()<.01
        buf = np.rint(vec).astype('<u4').tobytes()
        assert sha256(buf).hexdigest()==proof['body'] and json.loads(buf.rstrip(b'\0'))==[27,[0,0,23]]
        gate = read('gate')
        names = ['ordinary-recast-271102','analytic-recast-277102']
        assert set(data['panels'])==set(gate['rows'])==set(names)
        out = {k:panel(data['panels'][k],disk,gate['rows'][k],int(k[-6:])) for k in names}
    finally:
        disk.close()
    body = compact(dict(archive=data['archive'],checks=out))+b'\n'
    path = HOME/'recast_audit.json'
    if mode=='record':
        with path.open('xb') as f:
            f.write(body)
    assert path.read_bytes()==body
    for key,rows in out.items():
        print(key,{k:sum(a[k] for a in rows) for k in ('visible','fresh','initial','masks',
              'promotions','same_row_mask','dependent')})


if __name__=='__main__':
    main(sys.argv[1])
