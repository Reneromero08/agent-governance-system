"""Independently witness every origin using mounted parameters and integer shear arithmetic.

FRAME: readout
OFF-FRAME: identify conflicting native tape returns at a fixed promoted model
CARRIER: catalytic_tape
REPRO: bash audit_afterimage.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use a successful return to generate an experiment on missing information
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model handoff, supplied experiment interface and local derivatives
"""
from collections import Counter
import base64
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import zlib
import numpy as np
import torch

from kinetic_bank import HoloDriveV5
from EIGEN_HOLO.eigen_buddy.core.eigen_buddy_v4 import ContinuousShearSL4BlockV4

HOME = Path(__file__).resolve().parent
ARCHIVE = HOME/'afterimage.holo'
UNIT = 65536


def digest(x):
    return sha256(x.tobytes()).hexdigest()


def read(which):
    return json.loads((HOME/('afterimage_'+which+'.json')).read_text())


def mount(row,side):
    d = row['width']
    seed = row['seed']
    disk,_ = HoloDriveV5.mount(ARCHIVE,master_nonce=b'compass-091-demo',
                               generation=row['bank'][side] if 'bank' in row else row[side],
                               full_audit=True)
    try:
        tensors = disk.load_state_dict_numpy('block'+str(seed),verify=True,zero_copy=False)
        return {k:torch.from_numpy(x.copy()) for k,x in tensors.items()}
    finally:
        disk.close()


def author(row):
    return ContinuousShearSL4BlockV4(3,d_half=row['width'],hid_dim=12,
                                    use_translation=False,unitary_cayley=row['family']!='ordinary',
                                    unitary_mode='analytic_2x2' if row['family']=='analytic' else 'euler4').eval()


def run(m,h,x,undo):
    # Each block uses its own public native coefficients. No native inverse,
    # proxy, search scores or selected programs are needed to recover a tuple.
    t = x.copy()
    d = m.d_half
    for cond in (reversed(h) if undo else h):
        op = m.shear_blocks(cond)
        for i in (range(3,-1,-1) if undo else range(4)):
            src,dst = (t[:,d:],t[:,:d]) if i%2 else (t[:,:d],t[:,d:])
            shift = np.rint(np.einsum('bi,bij->bj',src,op[i].numpy())).astype('<i8')
            dst += -shift if undo else shift
        assert np.abs(t).max()<2**45
    return t


def inspect(m,b,h,x):
    sd = m.state_dict()
    assert sd.keys()==b.keys()
    assert all(v.float().numpy().tobytes()==b[k].numpy().tobytes() for k,v in sd.items())
    w = run(m,h,x,True)
    assert np.array_equal(run(m,h,w,False),x)
    y = torch.from_numpy(w).double()/UNIT
    for cond in h:
        y = m.step_forward(y,cond)
    assert torch.equal(y,torch.from_numpy(x).double()/UNIT)
    return w


def check_call(center,b,h,x,w0,call):
    direction = call['direction']
    raw = zlib.decompress(base64.b64decode(direction['bytes'],validate=True))
    vals = np.frombuffer(raw,dtype=direction['kind'])
    assert np.max(np.abs(vals))<=1
    alt = deepcopy(center)
    values = []
    k = 0
    for name,v in alt.named_parameters():
        if name=='shear_net.2.bias':
            assert torch.count_nonzero(v)==0
            continue
        f = b[name].numpy()
        z = f.astype('f8')
        ulp = np.minimum(np.nextafter(f,np.float32(np.inf))-z,z-np.nextafter(f,np.float32(-np.inf)))
        arr = z+(.49*ulp)*vals[k:k+v.numel()].reshape(f.shape)
        values.append(arr.ravel())
        k += v.numel()
        v.copy_(torch.from_numpy(arr))
    assert len(vals)==k and digest(np.concatenate(values))==call['model']
    w = inspect(alt,b,h,x)
    assert digest(w)==call['origin']
    assert np.flatnonzero((w!=w0).any(axis=1)).tolist()==call['rows']
    return w


def check_case(row,methods):
    rng = np.random.default_rng(row['seed'])
    h = list(torch.from_numpy(3*rng.standard_normal((64,3,3))).unbind(1))
    w = rng.integers(-524288,524289,(64,2*row['width']))
    a,b = mount(row,'prior'),mount(row,'deployed')
    src = author(row)
    center = author(row)
    src.load_state_dict(a)
    for key,param in center.named_parameters():
        param.copy_(b[key].double())
    x = run(src,h,w,False)
    assert digest(x)==row['endpoint'] and digest(w)==row['source_tape']
    assert np.array_equal(w,inspect(src,b,h,x))
    base = inspect(center,b,h,x)
    assert digest(base)==row['center']
    eligible = (w==base).all(axis=1)
    assert np.flatnonzero(eligible).tolist()==row['silent_pool']
    known = {w.tobytes(),base.tobytes()}
    all_origins = set(known)
    details = {}
    for method,calls in methods.items():
        found = {base.tobytes()}
        rows = np.zeros(64,dtype=bool)
        examples,curve = [],[]
        for turn,call in enumerate(calls):
            z = check_call(center,b,h,x,base,call)
            if 'seed' in call:
                assert call['seed']==row['seed']
            found.add(z.tobytes())
            more = (z!=base).any(axis=1)
            for j in np.flatnonzero(more&eligible&~rows)[:1]:
                examples.append(dict(seed=row['seed'],row=int(j),turn=turn+1,
                                     old=w[j].tolist(),other=z[j].tolist(),end=x[j].tolist()))
            rows |= more
            curve.append(int((rows&eligible).sum()))
        all_origins |= found
        details[method] = dict(curve=curve,rows=int(rows.sum()),tuples=len(found),
                               with_source=len(found|known),examples=examples)
    return details,len(all_origins)


@torch.no_grad()
def main():
    doc = read('records')
    dev = read('choice')
    assert sha256(ARCHIVE.read_bytes()).hexdigest()==doc['archive']
    assert sha256((HOME/'afterimage_choice.json').read_bytes()).hexdigest()==doc['choice']
    for i,c in enumerate(dev['captures']):
        check_case(c,{m:[stage['results'][i] for stage in cfg['trace']]
                      for m,cfg in dev['programs'].items()})
    print('36 development proposals verified',flush=True)
    for panel,p in doc['panels'].items():
        cases = [check_case(row,row['arms']) for row in p['cases']]
        for key,expected in p['curves'].items():
            rows = [m[key] for m,k in cases]
            assert np.sum([r['curve'] for r in rows],axis=0).tolist()==expected
            assert sum(r['rows'] for r in rows)==p['all_rows'][key]
            if key=='learned':
                print(panel,'joint counts including C',dict(Counter(r['tuples'] for r in rows)),
                      'with actual source',dict(Counter(r['with_source'] for r in rows)),
                      'all verified authors', [k for m,k in cases],flush=True)
                samples = [a for r in rows for a in r['examples']]
                print('sample',samples[:1],flush=True)
        print(panel,'verified',sum(len(s['curve']) for m,k in cases for s in m.values()),
              'proposals across',len(cases),'batches',flush=True)


def stopped():
    from afterimage_run import seal
    assert read('ledger')['seal']==seal()
    assert sha256(ARCHIVE.read_bytes()).hexdigest()=='4d2c8330380c58da58218cc9aaaafc64648a7c0857b8e2c4178d3da9b3d12cda'
    disk,_ = HoloDriveV5.mount(ARCHIVE,master_nonce=b'compass-091-demo',full_audit=True)
    try:
        groups = {t.group for t in disk.tensors.values()}
        assert groups=={'block'+str(i) for i in range(119091,119170)}
        assert len(disk.tensors)==316 and disk.generation==158
        for suffix in ('choice','cost','records','gate'):
            assert not (HOME/('afterimage_'+suffix+'.json')).exists()
        print('STOP 091: 79 ordinary captures, 158 generations, no policy or held-out captures.')
    finally:
        disk.close()


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    stopped()
