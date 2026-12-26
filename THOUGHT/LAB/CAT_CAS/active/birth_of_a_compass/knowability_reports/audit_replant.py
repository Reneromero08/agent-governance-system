"""Independent tick replay and exact separating functionals on spent records only.

FRAME: readout
OFF-FRAME: recover interrupted native loans after two rejected forward challenges
CARRIER: catalytic_tape
REPRO: bash audit_replant.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use counterfactual failures to expand the set of executable repairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU replay, forward service, bounded integer grammar, no hardware claim
"""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from math import gcd
import base64
import json
import sys
import zlib

import numpy as np
import torch
from audit_afterimage import HOME,author,run,digest,HoloDriveV5
from audit_backcast import parts,path,step

ARCHIVE = HOME/'replant.holo'


def read(name):
    return json.loads((HOME/('replant_'+name+'.json')).read_text())


def load(row,side):
    training = row['role']!='transfer'
    disk,_ = HoloDriveV5.mount(HOME/'backcast.holo' if training else ARCHIVE,
        master_nonce=b'compass-093-demo' if training else b'compass-094-demo',
        generation=row['bank'][side],full_audit=True)
    try:
        key = str(row['bank'].get('parent',row['seed']))
        state = disk.load_state_dict_numpy('block'+key,verify=True,zero_copy=False)
        model = author(row)
        expected = row['bank']['source' if side=='prior' else 'recipient']
        for name,target in model.state_dict().items():
            saved = torch.from_numpy(state[name].copy()).to(target.dtype)
            assert digest(saved.numpy())==expected[name]
            if side=='prior' or name in dict(model.named_parameters()):
                target.copy_(saved)
        return model
    finally:
        disk.close()


def alternative_model(c,seed,k):
    a = deepcopy(c)
    rng = np.random.default_rng(10000000+100*seed+k)
    for key,t in a.named_parameters():
        if key.endswith('2.bias'):
            continue
        y = t.numpy()
        x = y.astype('f4')
        lo = np.nextafter(x,np.float32(-np.inf)).astype('f8')
        hi = np.nextafter(x,np.float32(np.inf)).astype('f8')
        y += .49*np.minimum(y-lo,hi-y)*rng.uniform(-1.,1.,size=y.shape)
        assert np.array_equal(y.astype('f4'),x)
    return a


def branch(mats,w):
    # Obtain every single-edit location from the known first proposal's forward path.
    n,d = w.shape[0],w.shape[1]//2
    cur = w.copy()
    ranks,signs = [],[]
    for j,m in enumerate(mats):
        a = cur[:,d:] if j%2 else cur[:,:d]
        z = np.einsum('bi,bij->bj',a,m)
        resid = z-np.rint(z)
        denom = np.linalg.norm(a,axis=1)[:,None]/65536*np.linalg.norm(m,axis=1)
        ranks.append((.5-np.abs(resid))/np.maximum(denom,1.e-12))
        signs.append(np.where(resid>=0,1,-1))
        cur += step(cur,j,m)
    cut,col = np.divmod(np.hstack(ranks).argmin(1),d)
    for j in reversed(range(len(mats))):
        cur -= step(cur,j,mats[j])
        ids = np.flatnonzero(cut==j)
        cur[ids,(1-j%2)*d+col[ids]] -= signs[j][ids,col[ids]]
    return cur


def separator(points,w):
    # Eliminate coordinates of the initial differences. A nonzero last pivot gives
    # integer coefficients for a linear observable constant on every register.
    base = points[0]
    offsets = np.unique(points-base,axis=0)
    offsets = offsets[(offsets!=0).any(1)]
    width = len(w)
    end = len(offsets)
    pivots = {}
    for j,entries in enumerate(np.vstack((offsets,w-base)).T.tolist()):
        v = entries+[int(i==j) for i in range(width)]
        for i in range(end+1):
            if not v[i]:
                continue
            if i==end:
                normal = v[end+1:]
                def value(x):
                    return sum(a*int(b) for a,b in zip(normal,x,strict=True))
                assert all(value(p)==value(base) for p in points)
                assert value(w)!=value(base)
                return [normal,value(base),value(w)]
            if i not in pivots:
                pivots[i] = v
                break
            u = pivots[i]
            v = [u[i]*a-v[i]*b for a,b in zip(v,u,strict=True)]
            g = gcd(*v) or 1
            v = [a//g for a in v]
    return None


def inspect(row,ops,weights):
    n,seed,d = row['n'],row['seed'],row['width']
    rng = np.random.default_rng(seed)
    h = tuple(torch.from_numpy(rng.standard_normal((n,row['steps'],3))*3.).unbind(1))
    w = rng.integers(-row['limit'],row['limit']+1,(n,2*d))
    c = load(row,'deployed')
    live = row['role']=='transfer'
    a = load(row,'prior') if live else alternative_model(c,seed,0)
    assert all(digest(v.numpy())==row['bank']['source'][k] for k,v in a.state_dict().items())
    x = run(a,h,w,False)
    assert digest(x)==row['endpoint'] and digest(w)==row['origin']
    assert np.array_equal(run(a,h,x,True),w)
    bad = w.copy()
    bad[:,0] += 1
    assert (run(a,h,bad,False)!=x).any(1).all()
    proposals,replies = {},{}
    first = np.array(row['first_misses'])
    ids = np.array(row['unresolved'])
    stats = Counter(incoming=n,remaining=len(ids))
    for name,receipt in row['calls'].items():
        ix = {'start':np.arange(n),'signed':first}.get(name,ids)
        raw = zlib.decompress(base64.b64decode(receipt['proposal'],validate=True))
        q = np.frombuffer(raw,dtype='<i8').reshape(len(ix),2*d)
        answer = run(a,tuple(u[ix] for u in h),q,False)
        assert digest(answer)==receipt['reply']
        success = (answer==x[ix]).all(1)
        assert np.array_equal(success,(q==w[ix]).all(1))
        assert receipt['recovered']==ix[success].tolist()
        if name=='start':
            assert np.array_equal(q,run(c,h,x,True))
            assert np.array_equal(ix[~success],first)
        elif name=='signed':
            assert np.array_equal(ix[~success],ids)
        else:
            assert int(success.sum())==row['repairs'][name]
        proposals[name],replies[name] = q,answer
        stats.update(verified=len(ix),released=int(success.sum()))
    x,w = x[ids],w[ids]
    u = tuple(t[ids] for t in h)
    sub = np.searchsorted(first,ids)
    z,y = proposals['start'][ids],replies['start'][ids]
    r,v = proposals['signed'][sub],replies['signed'][sub]
    cy,cv = run(c,u,y,True),run(c,u,v,True)
    mats = parts(c,u)
    hx = branch(mats,z)
    invs = []
    for k in range(1,13):
        m = alternative_model(c,seed,k)
        invs.append([run(m,u,t,True) for t in (x,y,v)])
    copies = lambda t: np.repeat(t[:,None,:],12,axis=1)
    raw = [copies(t) for t in (z,r,cy,cv)]+list(np.array(invs).transpose(1,2,0,3))+[copies(hx)]
    assert digest(np.stack(raw,axis=1))==row['register_sha']
    regs = raw.copy()
    for i,j,k in ops:
        regs.append(regs[i]+regs[j]-regs[k])
    table = np.stack(regs,axis=1)
    correct = (table==w[:,None,None,:]).all(3)
    supports = correct.any(2)
    earliest = np.where(supports.any(1),supports.argmax(1),-1)
    added = earliest>=8
    stats.update(initial=int(((earliest>=0)&(earliest<8)).sum()),new=int(added.sum()))
    if not live:
        return stats,{}
    assert earliest.tolist()==row['first_register']
    assert np.array_equal(hx,proposals['branch'])
    chosen = np.array(row['choices']['learned'])
    rows = np.arange(len(ids))
    pred = table[rows,chosen//12,chosen%12]
    assert np.array_equal(pred,proposals['learned'])
    wins = (pred==w).all(1)
    assert int((wins&added).sum())==row['novel_hits']
    is_new = ~(table[:,:8]==pred[:,None,None,:]).all(3).any((1,2))
    mid = (path(mats,w)[0]+path(mats,cy)[0]==2*path(mats,z)[0]).all(2).any(1)
    stats.update(learned=int(wins.sum()),beyond_midpoint=int((wins&~mid).sum()),
        reachable_midpoint=int(mid.sum()),selected_added_register=int((chosen>=96).sum()),
        selected_new_value=int(is_new.sum()),selected_h_register=int(((chosen//12)==7).sum()),
        h_equals_w=int((hx==w).all(1).sum()),new_hits=int((added&wins).sum()))
    details = dict(added=[],obstructions=[])
    for j,i in enumerate(ids):
        if added[j]:
            # Independent calculation of the exact frozen score decomposition.
            t = table[j]
            def components(reg,k):
                q = t[reg,k]
                equal = (q==t).all(2)
                count = [equal.sum(),equal[reg].sum(),equal.any(1).sum()]
                err = [np.abs(t[5,k]-z[j]).sum(),np.abs(t[6,k]-r[j]).sum()]
                dist = [np.abs(q-z[j]).sum(),np.abs(q-r[j]).sum()]
                return np.array([weights[reg],*(weights[12:19]*np.log1p(count+err+dist)),weights[19]])
            actual = components(*divmod(chosen[j],12))
            best = max((components(g,k) for g,k in zip(*np.nonzero(correct[j]))),key=sum)
            gap = actual-best
            assert gap.sum()>=-1.e-8
            # A diagnostic attribution only. No modified ranking or new send.
            stats.update(new_beaten_by_h=int(chosen[j]//12==7),new_singleton=int(correct[j].sum()==1),
                         count_term_larger_than_gap=int(gap[1:4].sum()>gap.sum()),
                         register_term_larger_than_gap=int(gap[0]>gap.sum()))
            details['added'].append(dict(row=int(i),register=int(earliest[j]),winner=int(chosen[j]//12),
                support=int(correct[j].sum()),gap=gap.tolist()))
        elif earliest[j]<0:
            block = table[j,:8]
            merged = separator(block.reshape(-1,2*d),w[j])
            if merged is not None:
                stats.update(merged_impossible=1,single_impossible=1)
                details['obstructions'].append([int(i),'all',merged])
            else:
                parts_by_model = []
                for k in range(12):
                    cert = separator(block[:,k,:],w[j])
                    if cert is None:
                        break
                    parts_by_model.append(cert)
                if len(parts_by_model)==12:
                    stats.update(single_impossible=1)
                    details['obstructions'].append([int(i),'separate',parts_by_model])
    return stats,details


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('record','verify')
    doc = read('records')
    cfg = read('choice')['learned']
    assert not cfg['enabled'] and len(cfg['opcodes'])==4
    assert sha256(ARCHIVE.read_bytes()).hexdigest()==doc['archive']
    assert sha256((HOME/'replant_choice.json').read_bytes()).hexdigest()==doc['choice']
    assert [r['seed'] for r in doc['rows']]==list(range(193094,209094,1000))
    weights = np.asarray(cfg['words'][3:23],dtype='<u4').view('<f4').astype(float)
    by,details = {},{}
    for r in doc['rows']:
        stats,d = inspect(r,cfg['opcodes'],weights)
        by.setdefault(r['family'] if r['role']=='transfer' else r['role'],Counter()).update(stats)
        if d:
            details[r['seed']] = d
    for name,v in by.items():
        print(name,dict(v),flush=True)
    gate = read('gate')
    for name,panel in doc['panels'].items():
        family = name.split('-')[0]
        rows = [r for r in doc['rows'] if r['family']==family]
        for k,count in panel['totals'].items():
            assert count==sum(r['repairs'][k] for r in rows)
        assert gate['rows'][name]['candidate']['value']==by[family]['learned']
        assert gate['rows'][name]['baseline']['value']==max(v for k,v in panel['totals'].items()
                                                            if k not in ('learned','rollback'))
        for k,metric in [('primitive','initial'),('new','new'),('new_hits','new_hits')]:
            assert panel[k]==by[family][metric]
    evidence = HOME/'replant_audit.json'
    data = (json.dumps(dict(counts=by,details=details),sort_keys=True,separators=(',',':'))+'\n').encode()
    if mode=='record':
        with evidence.open('xb') as f:
            f.write(data)
    assert data==evidence.read_bytes()
    print('Integer replay, coverage, score components and separating witnesses verified.')


if __name__=='__main__':
    main(sys.argv[1])
