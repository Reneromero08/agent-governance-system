"""A fixed geometric reading of two closed archives. No training or new proposals.

FRAME: readout
OFF-FRAME: retrospective numerical audit of archived CatOS precision interventions
CARRIER: software_orbit
REPRO: bash phase_slabs.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether a discovered probe gives a coordinate of a shared decision region
BRANCH_STATUS: OPEN
OFF_MOONSHOT: model access for an external audit, no new controller or installed changes
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import sys

import numpy as np
import torch

from audit_afterimage import HOME
from audit_faultline import Replay
from audit_recast import ARMS, Verify


PINS = {
    'PHASE_SLABS_CHECK.md':'aa66cc4067d146b8b6f848b82919618b92ca2cf78db17a37629b7bc49a95f9b7',
    'recast.holo':'f26525fe0ef442bb544b0bf4b2e00e934e851af7f92b1fffab18ff7adcdcb391',
    'recast_records.json':'2a19e754a6e421ceaf482ca1ab2edc2d96ade036000b6707591da828d84554ee',
    'faultline.holo':'91a144e8a52399e67263fddc7d60fe43b35e5ad3bf49f520546a56905c5f688b',
    'faultline_records.json':'fb5f7fb49db7765b0aa3be2a210f8611114b5d8b8daa9d84360bf0de5650c83e',
    'audit_recast.py':'e9d66bebda11de5ac21716e99c2521e3deb729e152d70e5aebab3b1b06bc9bba',
    'audit_faultline.py':'3134faaf80b68da13dc1f9c8e2461655dfd85f9ada303d29d47080e11a19451a',
    'audit_afterimage.py':'243f33a79968d66e1bd1ae2fa29983444e8937d880080cef84ee4a1db8a2fbdf',
    '../../../../EIGEN_HOLO/eigen_buddy/core/eigen_buddy_v4.py':
        'f914404a826dbbbfd791b3b320d17693e9baad0f619cbd40c9fb2f4be288f370',
}
N = 1<<30
METHODS = ('probe','midpoint','rotate','direct','unchanged')


def sha(b):
    return sha256(b).hexdigest()


def events(a,b):
    # Use the same ordered state, including nontrainable buffers, in both families.
    params = list(a.state_dict(keep_vars=True).values())
    for v in params:
        v.requires_grad_(True)
    delta = torch.cat([(y-x.detach()).flatten() for x,y in
                       zip(params,b.state_dict().values(),strict=True)]).numpy()
    changed = np.flatnonzero(delta)
    return params,delta,changed


class Job:
    def __init__(self,a,w,ends,state):
        self.model,self.w,self.ends,self.state = a,w,ends,state
        self.memo = {}

    def inspect(self,i):
        if i in self.memo:
            return self.memo[i]
        # Derivatives hold the integer incoming tape fixed at every shear.
        # No information from the responses of a hybrid or deployed state.
        a,b = self.ends
        x = torch.tensor(self.w,dtype=torch.float64)
        left,right = x.chunk(2)
        u = torch.from_numpy((a+(b-a)*(i/N))[None,:])
        phases = []
        for s,m in enumerate(self.model.shear_blocks(u)):
            z = (left if s%2==0 else right)@m[0]
            phases.append(z)
            if s%2==0:
                right = right+z.detach().round()
            else:
                left = left+z.detach().round()
        z = torch.cat(phases)
        y = z.detach().numpy()
        q = int(np.argmax(np.abs(y-np.rint(y))))
        params,delta,ids = self.state
        dz = torch.autograd.grad(z[q],params,allow_unused=True)
        g = torch.cat([(t if t is not None else torch.zeros_like(v)).flatten()
                       for t,v in zip(dz,params,strict=True)]).numpy()
        h = g[ids]*delta[ids]
        assert np.isfinite(h).all()
        self.memo[i] = y,q,h,torch.cat((left,right)).numpy().astype('int64').tolist()
        return self.memo[i]

    def features(self,anchor,i):
        y,k,local,_ = self.inspect(i)
        _,q,h,_ = self.inspect(anchor)
        _,m,mid,_ = self.inspect(N//2)
        return [(y[q],h),(y[m],mid),(y[q],np.roll(h,len(h)//2)),(y[k],local),
                (0.,np.zeros_like(h))]


def pick(trace,k):
    if trace['opening'] is not None:
        return trace['opening']
    asked = set(map(tuple,trace['asks']))
    interior = [i for i,j in trace['asks'] if j==k and 0<i<N and (i,0) in asked]
    return interior[-1] if interior else 0


def predict(features,retained):
    # x_j=1 iff state entry j remains rounded. Every assay in a job
    # reuses the same displacement in 'probe' mode.
    pred = {}
    for m,inputs in zip(METHODS,zip(*features,strict=True),strict=True):
        y,H = map(np.asarray,zip(*inputs,strict=True))
        z = retained@H.T
        pred[m] = np.rint(y+z)!=np.rint(y)
    return pred


def unpack(masks,n):
    return np.unpackbits(np.frombuffer(b''.join(x.to_bytes((n+7)//8,'little') for x in masks),
                        dtype=np.uint8).reshape(len(masks),-1),bitorder='little',axis=1)[:,:n]


def count(stats,name,pred,ref):
    slot = stats.setdefault(name,{})
    for m,v in pred.items():
        assert v.shape==ref.shape
        bad = v!=ref
        slot.setdefault(m,Counter()).update(dict(
            queries=len(v),rows=v.size,actual_failed=int(ref.sum()),alarms=int(v.sum()),
            missed=int((bad&ref).sum()),spurious=int((bad&v).sum()),
            wrong_masks=int(bad.any(axis=1).sum()),
            wrong_pass=int((v.any(axis=1)!=ref.any(axis=1)).sum())))


def obstruction(masks,outcomes):
    # For bits the pair (AND, OR) encodes the exact coordinatewise integer sum.
    groups = [[i for i,m in enumerate(outcomes) if bool(m)==target] for target in (False,True)]
    large = int(len(groups[1])>len(groups[0]))
    def tokens(g):
        for i,j in combinations(groups[g],2):
            a,b = masks[i],masks[j]
            yield (a&b,a|b),(i,j)
    lookup = dict(tokens(1-large))
    for key,pair in tokens(large):
        if key in lookup:
            pairs = [pair,lookup[key]] if large==0 else [lookup[key],pair]
            ids = [i for p in pairs for i in p]
            return dict(ids=ids,sizes=[masks[i].bit_count() for i in ids],
                        failed=[outcomes[i] for i in ids],masks=[hex(masks[i]) for i in ids])
    return None


def geometry(jobs,k,record,mat):
    # Derive coordinate intervals using only the original at each location.
    ids = sorted({j for j,i,_ in record['rows']})
    anchors = {j:pick(r['trace'],k) for j,r in zip(ids,record['jobs'],strict=True)}
    rows = [(j,i) for j,i,_ in record['rows']]
    f = [jobs[j].features(anchors[j],i) for j,i in rows]
    H = np.array([jobs[j].inspect(anchors[j])[2] for j in ids])
    result = predict(f,mat)
    bounds = []
    for j,h in zip(ids,H,strict=True):
        y = np.array([z[0][0] for z,(s,i) in zip(f,rows,strict=True) if s==j])
        offset = np.rint(y)-y
        lo,hi = max(offset)-.5,min(offset)+.5
        z = mat@h
        bounds.append(dict(job=j,anchor=anchors[j],index=jobs[j].inspect(anchors[j])[1],
                     lower=float(lo),upper=float(hi),support_low=float(h[h<0].sum()),
                     support_high=float(h[h>0].sum()),below=int((z<lo).sum()),above=int((z>hi).sum())))
    return result,dict(rank=int(np.linalg.matrix_rank(H)),bounds=bounds,
        normal_sha=sha(H.tobytes())),H

def recast(c,stats):
    env = Verify(c)
    k = env.k
    state = events(env.a,env.b)
    assert len(state[2])==k
    jobs = [Job(env.a,w,e,state) for w,e in zip(env.w,env.h,strict=True)]
    z = c['issued']
    actions = [int(s,16) for s in z['responses']]
    pos = {x:i for i,x in enumerate(actions)}
    full = (1<<k)-1
    later = [int(z['outcomes'][m]['solution'],16) for m in ARMS]
    later += [0,full]
    pred,coords,H = geometry(jobs,k,c['visible'],1.-unpack(actions,k))
    fresh,other,_ = geometry(jobs,k,c['hidden'],1.-unpack(later,k))
    # First use of target masks for scoring.
    answers = list(z['responses'].values())
    ref = unpack(answers,len(c['visible']['rows'])).astype(bool)
    held = unpack([c['held_back'][m] for m in ARMS]+[c['holdout_initial'],0],
                  len(c['hidden']['rows'])).astype(bool)
    count(stats,'visible',pred,ref)
    keep = [i for i,x in enumerate(actions) if x not in (0,full)]
    count(stats,'visible_partial',{m:a[keep] for m,a in pred.items()},ref[keep])
    for label,idx in [('later',slice(-2)),('later_endpoints',slice(-2,None)),
                      ('later_partial',[i for i,x in enumerate(later[:-2]) if x not in (0,full)])]:
        count(stats,label,{m:v[idx] for m,v in fresh.items()},held[idx])
    logs = {}
    for label,guess,truth in [('visible',pred,ref),('later',fresh,held)]:
        g = guess['probe']
        logs[label] = dict(n=len(g),mask_errors=int((g!=truth).any(axis=1).sum()),
                           sample=np.argwhere(g!=truth)[:3].tolist(),sha=sha(g.tobytes()))
    conflicts = Counter()
    for e in z['outcomes']['learn']['events']:
        if not e['promoted']:
            continue
        b,u,t = int(e['base'],16),1<<e['entry'],int(e['context'],16)
        ix = [pos[x] for x in (b,b|u,b|t,b|u|t)]
        a,d,l,r = (answers[i] for i in ix)
        assert a and d and l and not r
        if a==d:
            conflicts['same'] += 1
            conflicts['exact'] += int(np.array_equal(pred['probe'][ix],ref[ix]))
            conflicts['separated'] += int(pred['probe'][ix[2]].any() and not pred['probe'][ix[3]].any())
    proof = obstruction(actions,answers)
    return dict(seed=c['seed'],k=k,visible=coords,later=other,conflicts=conflicts,
                certificate=proof,results=logs)


def faultline(c,stats):
    env = Replay(c,c['family'],c['width'],False)
    k = env.k
    state = events(env.models[0],env.models[k])
    assert len(state[2])==k
    out = {}
    for row in c['rows']:
        j = row['job']
        job = Job(env.models[0],env.tapes[j],env.ends[j],state)
        for method in ('learn','d24'):
            if method not in row['traces']:
                continue
            trace = row['traces'][method]
            anchor = pick(trace,k)
            requests = [(i,p) for i,p in trace['asks'] if 0<p<k]
            if not requests:
                continue
            assert all(i==anchor for i,p in requests)
            f = job.features(anchor,anchor)
            mat = (np.arange(k)[None,:] < np.array([p for i,p in requests])[:,None]).astype(float)
            pred = predict([f],mat)
            answers = {(i,p):y for i,p,y in row['terminal']}
            assert answers[anchor,0]==job.inspect(anchor)[3]
            truth = np.array([[answers[i,p]!=answers[i,0]] for i,p in requests])
            count(stats,method,pred,truth)
            out.setdefault(method,Counter()).update(dict(jobs=1,errors=int((pred['probe']!=truth).any())))
    return dict(seed=c['seed'],groups=out)


def main():
    if not __debug__ or sys.argv[1:] not in ([],['record']):
        raise RuntimeError('assertions required, pass record only on initial read')
    assert torch.get_num_threads()==1
    for name,pin in PINS.items():
        assert sha((HOME/name).read_bytes())==pin,name
    # The Lab verifies Compass-local files in sources and cross-lane inputs in seal.
    local = {k:v for k,v in PINS.items() if '/' not in k}
    local['phase_slabs.py'] = sha((HOME/'phase_slabs.py').read_bytes())
    seal = {str((HOME/k).resolve().relative_to(HOME.parents[3])):v for k,v in PINS.items()}
    report = dict(sources=local,seal=seal,program=local['phase_slabs.py'],panels={})
    for name,method in [('recast',recast),('faultline',faultline)]:
        data = json.loads((HOME/(name+'_records.json')).read_bytes())
        assert data['archive']==PINS[name+'.holo']
        for label,group in data['panels'].items():
            stats = {}
            details = [method(c,stats) for c in group['cases']]
            report['panels'][label] = dict(stats=stats,details=details)
            for metric,vals in stats.items():
                print(label,metric,vals['probe']['queries'],vals['probe']['rows'],
                      'wrong masks',[(m,u['wrong_masks']) for m,u in vals.items()],flush=True)
    path = HOME/'phase_slabs.json'
    buf = (json.dumps(report,indent=1,sort_keys=True,allow_nan=False)+'\n').encode()
    if sys.argv[1:]:
        with path.open('xb') as f:
            f.write(buf)
    assert path.read_bytes()==buf
    print('Verified',sha(buf))


if __name__=='__main__':
    main()
