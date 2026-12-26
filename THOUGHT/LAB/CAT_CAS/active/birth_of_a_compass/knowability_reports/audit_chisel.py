"""Independent integer replay of hypotheses and all sender-facing challenges.

FRAME: readout
OFF-FRAME: certify a fresh return using three observed inverse constraints
CARRIER: catalytic_tape
REPRO: bash audit_chisel.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn contradictory inverse measurements into executable test programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: native CPU software, forward recontact and local instrument edits, no hardware claim
"""
from collections import Counter
from hashlib import sha256
import base64
import json
import sys
import zlib
import numpy as np
import torch

from audit_afterimage import HOME,author,run,digest,HoloDriveV5
from audit_replant import alternative_model
from audit_backcast import parts

FILE = HOME/'chisel.holo'
NONCE = b'compass-095-demo'


def read(name):
    return json.loads((HOME/('chisel_'+name+'.json')).read_text())


def source(row,side):
    disk,_ = HoloDriveV5.mount(FILE,master_nonce=NONCE,
        generation=row['bank'][side],full_audit=True)
    try:
        model = author(row)
        state = disk.load_state_dict_numpy('block'+str(row['seed']),verify=True,zero_copy=False)
        expected = row['bank']['source' if side=='prior' else 'recipient']
        for name,target in model.state_dict().items():
            saved = torch.from_numpy(state[name].copy()).to(target.dtype)
            assert digest(saved.numpy())==expected[name]
            if side=='prior' or name in dict(model.named_parameters()):
                target.copy_(saved)
        return model
    finally:
        disk.close()


def packet(disk,row,proposals):
    seed = row['seed']
    raw = disk.get_slot('recoup','chisel'+str(seed))
    assert len(raw)==256*len(row['programs'])
    assert sha256(raw).hexdigest()==row['packet']['sha']
    sealed = disk.get_slot('recoup','choices'+str(seed))
    assert sha256(sealed).hexdigest()==row['seal']
    item = json.loads(sealed)
    assert item['programs']==row['programs']
    for k,v in item['proposals'].items():
        assert v==digest(proposals[k])
    q = np.linalg.qr(np.random.default_rng(seed+2).normal(size=(32,32)))[0]
    fields = np.frombuffer(raw,dtype='<f8').reshape(-1,32)@q.T
    assert np.abs(fields-np.rint(fields)).max()<.001
    for v,p in zip(np.rint(fields).astype('<u4'),row['programs'],strict=True):
        assert v[:2].tolist()==[p['root'],p['depth']]
        for j,s in enumerate(p['steps'][:p['depth']]):
            z = v[2+4*j:6+4*j]
            assert s['edit']==[int(z[0]),int(z[1]),float(z[2:].view('<f8')[0])]
        assert not v[2+4*p['depth']:].any()


def apply(mats,bias,states,forward=False):
    # Use one copy per input, iterating shear matrices in the appropriate direction.
    n,width = states.shape
    d = width//2
    x = states.copy()
    for j in (range(len(mats)) if forward else reversed(range(len(mats)))):
        src,dst = (x[:,d:],x[:,:d]) if j%2 else (x[:,:d],x[:,d:])
        raw = np.einsum('bi,bij->bj',src,mats[j])
        shift = np.rint(raw+bias[j]).astype('<i8')
        dst += shift if forward else -shift
    return x


def residual(states,known):
    return (states[:,1:]-known).reshape(len(states),-1)


def eval_law(p,x):
    return sum(k*int(x[a])*(int(x[b]) if b>=0 else 1) for a,b,k in p['terms'])


def check_path(maps,targets,known,program):
    # Reconstruct all twelve recorded choices on this path without consulting w.
    work = maps[program['parent']]
    l,d = work.shape[0],work.shape[1]
    biases = np.zeros((l,d))
    history = []
    for stage in program['steps'][:program['depth']]:
        cur = targets.copy()
        tests = {}
        for j in reversed(range(l)):
            src,dst = (cur[:,d:],cur[:,:d]) if j%2 else (cur[:,:d],cur[:,d:])
            y = np.einsum('bi,ij->bj',src,work[j])+biases[j]
            diff = np.einsum('bi,kij->kbj',src,maps[1:,j]-maps[0,j])
            sigma = np.sqrt(np.mean(diff*diff,axis=0))
            for k in range(d):
                if biases[j,k] or not np.any(work[j,:,k]):
                    continue
                for sign in [-1,1]:
                    gaps = .5-sign*(y[:,k]-np.rint(y[:,k]))
                    for pos,threshold in enumerate(gaps):
                        if threshold>=1:
                            continue
                        end = min([1.]+[float(h) for h in gaps if h>threshold])
                        delta = sign*(threshold+min(1.e-6,(end-threshold)/2))
                        rank = (threshold/max(sigma[pos,k],1.e-12),j,k,sign,pos)
                        key = j,k,delta
                        if key not in tests or rank<tests[key]:
                            tests[key] = rank
            dst -= np.rint(y).astype('<i8')
        choices = sorted(tests,key=tests.get)[:12]
        costs,values = [],[]
        for j,k,shift in choices:
            trial = biases.copy()
            trial[j,k] = shift
            result = apply(work[:,None],trial[:,None],targets,False)
            error = (result[1:]-known).ravel()
            costs.append(int(np.abs(error).sum()))
            values.append(eval_law(stage['law'],error) if 'law' in stage else 0)
        plain = int(np.argmin(costs))
        possible = [k for k,v in enumerate(values) if 'law' in stage and abs(v)<stage['law']['k']]
        selected = min(possible,key=costs.__getitem__) if possible else plain
        assert (plain,selected)==(stage['plain'],stage['pick'])
        assert list(choices[selected])==stage['edit']
        j,k,shift = choices[selected]
        biases[j,k] = shift
        history.append([costs[plain],costs[selected]])
    return history


def analyze(row,disk):
    seed,n,d = row['seed'],row['n'],row['width']
    a,c = source(row,'prior'),source(row,'deployed')
    rng = np.random.default_rng(seed)
    h = tuple(torch.from_numpy(rng.standard_normal((n,row['steps'],3))*3.).unbind(1))
    w = rng.integers(-row['limit'],row['limit']+1,(n,2*d))
    x = run(a,h,w,False)
    assert digest(x)==row['endpoint'] and digest(w)==row['origin']
    assert np.array_equal(run(a,h,x,True),w)
    alt = w.copy()
    alt[:,0] += 1
    assert (run(a,h,alt,False)!=x).any(1).all()
    source_ids = [np.arange(n)]+[np.asarray(row[k]) for k in ('first_misses','unresolved','fourth')]
    ids = source_ids[-1]
    prefix = ['start','signed','third']
    qs,replies,ok = {},{},{}
    stats = Counter(rows=n,fourth=len(ids))
    for key,call in row['calls'].items():
        j = prefix.index(key) if key in prefix else 3
        ix = source_ids[j]
        raw = zlib.decompress(base64.b64decode(call['proposal'],validate=True))
        q = np.frombuffer(raw,dtype='<i8').reshape(len(ix),2*d)
        answer = run(a,tuple(t[ix] for t in h),q,False)
        assert digest(answer)==call['reply']
        match = (answer==x[ix]).all(1)
        assert np.array_equal(match,(q==w[ix]).all(1))
        assert ix[match].tolist()==call['recovered']
        if j<3:
            assert np.array_equal(ix[~match],source_ids[j+1])
        else:
            assert int(match.sum())==row['counts'][key]
            ok[key] = match
        pick = np.searchsorted(ix,ids)
        qs[key],replies[key] = q[pick],answer[pick]
        stats.update(challenges=len(ix),released=int(match.sum()))
    packet(disk,row,qs)
    known = np.stack([qs[k] for k in prefix],axis=1)
    target = np.stack([x[ids],*(replies[k] for k in prefix)],axis=1)
    u = tuple(t[ids] for t in h)
    maps,initial = [],[]
    for k in range(13):
        model = c if k==0 else alternative_model(c,seed,k)
        maps.append(parts(model,u))
        initial.append(np.stack([run(model,u,s,True) for s in target.transpose(1,0,2)],axis=1))
    candidates = np.stack(initial,axis=1)
    independent = ~(candidates[:,:,0]==w[ids,None,:]).all(2).any(1)
    novel = ok['learned']&independent
    assert ids[novel].tolist()==row['positions']
    parent = np.array([p['parent'] for p in row['programs']])
    ix = np.arange(len(ids))
    errors = [residual(t,known) for t in initial]
    assert np.array_equal(np.abs(np.stack(errors,1)).sum(2).argmin(1),parent)
    basis = np.array(maps)[parent,:,ix].transpose(1,0,2,3)
    biases = np.zeros(basis.shape[:-1])
    pool = list(initial)
    for level in range(3):
        active = [i for i,p in enumerate(row['programs']) if level<len(p['steps'])]
        if not active:
            break
        for i in active:
            record = row['programs'][i]['steps'][level]
            j,k,v = record['edit']
            assert biases[j,i,k]==0 and 0<abs(v)<1
            biases[j,i,k] = v
            if 'law' in record:
                law = record['law']
                assert law['k']!=0 and eval_law(law,[0]*(6*d))==0
                assert all(eval_law(law,e[i])==law['k'] for e in errors)
        new = np.stack([apply(basis,biases,s) for s in target.transpose(1,0,2)],axis=1)
        for j in range(4):
            assert np.array_equal(apply(basis,biases,new[:,j],True),target[:,j])
        child = pool[-1].copy()
        child[active] = new[active]
        pool.append(child)
        current = residual(child,known)
        errors.append(current)
        for i in active:
            record = row['programs'][i]['steps'][level]
            assert int(abs(current[i]).sum())==record['loss']
            if 'law' in record:
                val = eval_law(record['law'],current[i])
                assert record['after']==val
                assert record['used']==(abs(val)<record['law']['k'])
    paths = np.stack(pool,1)
    loss = np.abs(np.stack(errors,1)).sum(2)
    fresh = ~(paths[:,:,0,None,:]==known[:,None]).all(3).any(2)
    index = np.where(fresh|~fresh.any(1,keepdims=True),loss,np.inf).argmin(1)
    assert np.array_equal(paths[ix,index,0],qs['learned'])
    assert np.array_equal(paths[:,0,0],known[:,0])
    dependent,examples = [],[]
    for i,p in enumerate(row['programs']):
        j = int(index[i])
        assert (p['root'],p['depth'])==((j,0) if j<13 else (parent[i],j-12))
        steps = p['steps'][:p['depth']]
        redirected = [s['pick']!=s['plain'] for s in steps]
        if p['steps']:
            first = p['steps'][0]
            if 'law' in first:
                stats['quadratic_first' if any(b>=0 for _,b,_ in first['law']['terms'])
                      else 'linear_first'] += 1
            else:
                stats['no_first_law'] += 1
        else:
            stats['initial_fit'] += 1
        if ok['learned'][i]:
            stats['verified_depth_'+str(len(steps))] += 1
        if novel[i]:
            stats['novel'] += 1
            stats['novel_direct_missed'] += int(not ok['direct'][i])
            stats['novel_redirected'] += int(any(redirected))
            stats['novel_wide_missed'] += int(not ok['wide'][i])
            stats['novel_without_fixed'] += int(not any(ok[key][i] for key in ('direct','branch','wide','initial')))
            pairs = [k for k,(s,t) in enumerate(zip(steps,steps[1:]))
                     if s['used'] and t['used'] and s['law']!=t['law']]
            if pairs and not ok['static'][i] and not ok['once'][i]:
                dependent.append(int(ids[i]))
                trace = check_path(np.asarray(maps)[:,:,i],target[i],known[i],p)
                print('Direct/selected losses at same parent',seed,ids[i],trace,flush=True)
                stats['both_changed_choices'] += int(any(redirected[k] and redirected[k+1] for k in pairs))
                stats['dependent_direct_missed'] += int(not ok['direct'][i])
                examples.append(dict(seed=seed,row=int(ids[i]),program=p,truth=w[ids[i]].tolist(),
                                     siblings=loss[i,:13].tolist(),trajectory=loss[i,13:].tolist(),
                                     won=[k for k in ok if ok[k][i]]))
    assert dependent==row['dependent']
    fit = loss.min(axis=1)==0
    distinct = np.ones(len(ids),dtype=bool)
    for i,j in [(0,1),(0,2),(1,2)]:
        distinct &= (known[:,i]!=known[:,j]).any(1)
    assert distinct[np.isin(ids,dependent)].all()
    # Joint fit must be a fresh proposal, since X differs from all three replies.
    assert np.array_equal(fit,loss[ix,index]==0)
    # Witness a genuine alternate native origin using the three known calls.
    # The two inputs for X differ. The sibling agrees on all known forward pairs.
    for i in np.flatnonzero((loss[:,:13].min(1)==0)&~ok['learned']):
        k = int(index[i])
        assert 1<=k<=12 and distinct[i]
        alternative = alternative_model(c,seed,k)
        q = paths[i,k,0]
        assert max(abs(q))<=row['limit'] and (q!=w[ids[i]]).any()
        for j,question in enumerate([q,*known[i]]):
            state = torch.from_numpy(question[None].copy()).double()/65536
            for t in u:
                state = alternative.step_forward(state,t[i:i+1])
            assert np.array_equal((state.numpy()[0]*65536),target[i,j])
        print('Distinct native original consistent with all three probes',seed,int(ids[i]),k)
    print(seed,'three distinct attempts',int(distinct.sum()),'joint fits',int(fit.sum()),
          'certified fits',int((fit&ok['learned']).sum()),'certified nonfits',
          int((~fit&ok['learned']).sum()),flush=True)
    stats.update(dependent=len(dependent),unreachable_initial=int(independent.sum()),
        direct_unique=int((ok['direct']&~ok['learned']).sum()),
        learned_unique=int((ok['learned']&~ok['direct']).sum()),
        learned=int(ok['learned'].sum()),initial=int(ok['initial'].sum()))
    return stats,examples


@torch.no_grad()
def audit(mode):
    assert __debug__ and mode in ('record','verify')
    doc = read('records')
    assert sha256(FILE.read_bytes()).hexdigest()==doc['archive']
    assert [r['seed'] for r in doc['rows']]==list(range(211095,219095,1000))
    by,examples = {},[]
    disk,_ = HoloDriveV5.mount(FILE,master_nonce=NONCE,full_audit=True)
    try:
        for row in doc['rows']:
            counts,ex = analyze(row,disk)
            by.setdefault(row['family'],Counter()).update(counts)
            examples.extend(ex)
            print(row['seed'],'verified',flush=True)
    finally:
        disk.close()
    gate = read('gate')
    for key,panel in doc['panels'].items():
        family = key.split('-')[0]
        print(family,dict(by[family]),flush=True)
        for k,v in panel['totals'].items():
            assert sum(r['counts'][k] for r in doc['rows'] if r['family']==family)==v
        for k in ('novel','dependent'):
            assert by[family][k]==panel[k]
        assert gate['rows'][key]['candidate']['value']==by[family]['learned']
        assert gate['rows'][key]['baseline']['value']==max(v for k,v in panel['totals'].items() if k!='learned')
    payload = (json.dumps(dict(counts=by,examples=examples),sort_keys=True,separators=(',',':'))+'\n').encode()
    dest = HOME/'chisel_audit.json'
    if mode=='record':
        with dest.open('xb') as f:
            f.write(payload)
    assert payload==dest.read_bytes()
    print('Hypotheses, equations, packet, chronology, exact releases and score verified.')


if __name__=='__main__':
    audit(sys.argv[1])
