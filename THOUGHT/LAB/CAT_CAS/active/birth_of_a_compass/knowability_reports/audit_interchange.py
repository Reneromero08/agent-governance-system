"""Reconstruct all 57,600 trials from V5 using precomputed operations and independent NumPy integer updates.

FRAME: readout
OFF-FRAME: cross-generation behavioral equivalence in software
CARRIER: catalytic_tape
REPRO: bash interchange.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an experiment for checking reversible model deployment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied trace interface, no hardware or general equivalence claim
"""
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np
import torch
from kinetic_bank import HoloDriveV5
from EIGEN_HOLO.eigen_buddy.core.eigen_buddy_v4 import ContinuousShearSL4BlockV4

HERE = Path(__file__).resolve().parent
FILE = HERE/'interchange.holo'


def read(name):
    return json.loads((HERE/('interchange_'+name+'.json')).read_bytes())


def mount(generation=None):
    return HoloDriveV5.mount(FILE,master_nonce=b'compass-089-demo',
                              generation=generation,full_audit=True)[0]


def hash_bytes(x):
    return sha256(x).hexdigest()


def program():
    drive = mount()
    try:
        raw = drive.get_slot('interchange','policy')
    finally:
        drive.close()
    data = json.loads(raw)
    # Independent decode of the one selected program. Explicitly
    # fail on a different instruction sequence.
    fields = data['words']
    assert fields[:11]==[5,2,0,129,0,0,0,0,4907,0,0] and len(fields)==13
    limit = struct.unpack('<d',struct.pack('<II',*fields[-2:]))[0]
    assert limit==.499956729618134 and data['validation']==[7,7]
    return limit,hash_bytes(raw)


def tensor_state(group,generation):
    drive = mount(generation)
    try:
        return drive.load_state_dict_numpy(group,verify=True,zero_copy=False)
    finally:
        drive.close()


def operations(parameters,u,mode):
    model = ContinuousShearSL4BlockV4(3,d_half=4,hid_dim=12,use_translation=False,
                 unitary_cayley=mode!='ordinary',
                 unitary_mode='analytic_2x2' if mode=='analytic' else 'euler4')
    model.load_state_dict({k:torch.from_numpy(v.copy()).double() for k,v in parameters.items()})
    mats,skip = model.eval().precompute_sequence_ops(torch.from_numpy(u[:,None,:]))
    assert skip is None
    return mats[:,0].numpy()


def integer_step(w,mats,invert=False):
    dst = w.copy()
    pre = []
    for j in (range(3,-1,-1) if invert else range(4)):
        source = dst[:,4:] if j%2 else dst[:,:4]
        target = dst[:,:4] if j%2 else dst[:,4:]
        dot = (source[:,:,None]*mats[:,j]).sum(axis=1)
        target += (-1 if invert else 1)*np.rint(dot).astype(np.int64)
        pre.append(dot)
    return dst,np.concatenate(pre,axis=1)


def recompute(receipt,states,mode,limit,example=None):
    seed = receipt['seed']
    m = receipt['local_undo']
    key = 'block'+str(seed)
    a,b = [tensor_state(key,states[key][name]) for name in ('prior','deployed')]
    for k in a:
        assert a[k].dtype==np.float64 and b[k].dtype==np.float32
        assert np.array_equal(a[k].astype('f4'),b[k])
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((m,3))*3
    w = rng.integers(-524288,524289,size=(m,8))
    assert hash_bytes((w/65536.).tobytes()+u.tobytes())==receipt['inputs']
    sa,sb = operations(a,u,mode),operations(b,u,mode)
    ax,z = integer_step(w,sa)
    bx,q = integer_step(w,sb)
    cross = integer_step(ax,sb,True)[0]
    assert np.array_equal(integer_step(ax,sa,True)[0],w)
    assert np.array_equal(integer_step(bx,sb,True)[0],w)
    assert np.array_equal(integer_step(cross,sb)[0],ax)
    for name,arr in [('sender',ax),('receiver',bx),('cross',cross)]:
        assert hash_bytes((arr/65536.).tobytes())==receipt[name]
    drift = (ax!=bx).any(axis=1)
    assert np.array_equal(drift,(cross!=w).any(axis=1))
    split = np.rint(z)!=np.rint(q)
    assert np.array_equal(split.any(axis=1),drift)
    assert np.bincount(split[drift].argmax(axis=1)//4,minlength=4).tolist()==receipt['first_shear']
    r = np.abs(z-np.rint(z))
    stretch = np.linalg.norm(sa,axis=2).reshape(m,16)
    risk = stretch/np.maximum(1e-12,np.abs(limit-r))
    if example is not None:
        bundle,position = example
        i = 24*bundle+position
        j = int(np.flatnonzero(split[i])[0])
        assert drift[i] and np.argmax(risk.reshape(-1,24,16)[bundle].max(axis=1))==position
        print(json.dumps(dict(seed=seed,bundle=bundle,position=position,first_scalar=j,
              input=w[i].tolist(),conditioning=u[i].tolist(),sender=ax[i].tolist(),
              receiver=bx[i].tolist(),foreign_undo=cross[i].tolist(),
              pre=[z[i,j],q[i,j]],rounded=[int(np.rint(z[i,j])),int(np.rint(q[i,j]))],
              selected_scalar=int(risk[i].argmax())),sort_keys=True))
    def choices(x):
        return np.argsort(-x.max(axis=1).reshape(-1,24),axis=1,kind='stable')[:,:3]
    return drift.reshape(-1,24),choices(risk),choices(r),float(r.max())


def unpack(code,n):
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(code),dtype='uint8'),bitorder='little')
    return bits.astype(bool).reshape(n,24)


@torch.no_grad()
def audit():
    r,c,g = read('records'),read('choices'),read('gate')
    assert hash_bytes(FILE.read_bytes())==r['bank_sha256']
    assert hash_bytes((HERE/'interchange_choices.json').read_bytes())==r['choices_sha256']
    assert hash_bytes(json.dumps(r['learning'],sort_keys=True,separators=(',',':')).encode())==c['training']
    limit,digest = program()
    assert digest==c['program']==r['learning']['policy']['seal']
    for i,s in enumerate(r['learning']['source']):
        y,_,_,ceiling = recompute(s,r['bank'],'ordinary',limit)
        assert np.array_equal(y,unpack(r['learning']['outcomes'][i],len(y)))
        if i==0:
            assert abs(ceiling-limit)<1e-9
    for name,p in r['panels'].items():
        # Show the first registered joint rescue, selected in original
        # bundle order without filtering for size or failure coordinate.
        index = p['witnesses'][0]
        position = c['actions'][name]['candidate'][index][0]
        rows = [recompute(s,r['bank'],name.split('-')[0],limit,
                          (index%576,position) if j==index//576 else None)
                for j,s in enumerate(p['sources'])]
        truth,proposal,stage1 = [np.vstack(col) for col in list(zip(*rows))[:3]]
        assert np.array_equal(truth,unpack(p['outcomes'],1152))
        assert truth.sum()==p['positive'] and truth.any(axis=1).sum()==p['possible']
        actions = c['actions'][name]
        assert np.array_equal(proposal,actions['candidate'])
        assert np.array_equal(stage1,actions['first']) and np.array_equal(stage1,actions['near'])
        masks = {}
        for k,rank in actions.items():
            assert all(len(set(x))==3 and min(x)>=0 and max(x)<24 for x in rank)
            found = np.take_along_axis(truth,np.array(rank),axis=1)
            masks[k] = found[:,0]
            fixed = k in {'cold','amplitude','near','scaled','condition','column'}
            assert masks[k].sum()==p['first'][k]
            assert found[:,:(3 if fixed else 1)].any(axis=1).sum()==p['budget'][k]
        rescued = np.flatnonzero(masks['candidate'] & ~masks['raw'] & ~masks['scramble'])
        assert rescued.tolist()==p['witnesses']
        row = g['rows'][name]
        assert len(rescued)==row['signal'] and row['noise']==0
        assert row['baseline']['value']==p['budget']['condition']==max(p['budget'].values())
        assert row['candidate']['value']==masks['candidate'].sum()
        print(name,'exact',truth.size,'divergent',truth.sum(),'eligible',p['possible'],
              'selected',masks['candidate'].sum(),'shared with nearest',
              (proposal[:,0]==stage1[:,0]).sum(),'unique rescues',len(rescued))
    print('Exact independent replay including lossless and FP32 historical states.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    audit()
