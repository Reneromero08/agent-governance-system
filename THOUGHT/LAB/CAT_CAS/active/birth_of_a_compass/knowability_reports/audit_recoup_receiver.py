"""Run the independent receiver on each sealed packet, passing only endpoint and remounted coefficients.

FRAME: readout
OFF-FRAME: exact loan return across a CatOS model change
CARRIER: catalytic_tape
REPRO: bash audit_recoup.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a learned failure measurement into a portable recovery experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied trace and coding interface, no hardware or space bound
"""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch

import recoup_receiver as receiver
from kinetic_bank import HoloDriveV5
from formalgen.lean_certifier import certify_lean_source
from EIGEN_HOLO.eigen_buddy.core.eigen_buddy_v4 import ContinuousShearSL4BlockV4

HERE = Path(__file__).resolve().parent
FILE = HERE/'recoup.holo'


def cold(name,g,kind,d):
    drive,_ = HoloDriveV5.mount(FILE,master_nonce=b'compass-090-demo',generation=g,full_audit=True)
    try:
        values = drive.load_state_dict_numpy(name,verify=True,zero_copy=False)
    finally:
        drive.close()
    block = ContinuousShearSL4BlockV4(3,d_half=d,hid_dim=12,use_translation=False,
                    unitary_cayley=True,unitary_mode='analytic_2x2' if kind=='analytic' else 'euler4')
    block.load_state_dict({k:torch.from_numpy(v.copy()).double() for k,v in values.items()})
    return block.eval()


def hash_tape(w):
    return sha256(w.astype('<i8').tobytes()).hexdigest()


@torch.no_grad()
def verify():
    cert = certify_lean_source((HERE/'RecoupDirection.lean').read_text())
    assert cert.passed and cert.status=='lean_kernel_verified',cert.compiler_output
    print(cert.compiler_output)
    result = json.loads((HERE/'recoup_records.json').read_text())
    assert sha256(FILE.read_bytes()).hexdigest()==result['archive']
    for name,r in result['panels'].items():
        drive,_ = HoloDriveV5.mount(FILE,master_nonce=b'compass-090-demo',full_audit=True)
        try:
            raw = drive.get_slot('recoup',name+'-candidate')
        finally:
            drive.close()
        assert sha256(raw).hexdigest()==r['hashes']['candidate'] and len(raw)==r['bytes']['candidate']
        code,parts = receiver.unpack(raw)
        table = np.zeros((4,4),dtype=np.int64)
        for meta,msg in zip(r['captures'],parts,strict=True):
            seed = meta['seed']
            d,n,t = meta['d'],meta['count'],meta['steps']
            def model(which):
                return cold('block'+str(seed),meta['bank'][which],meta['mode'],d)
            rng = np.random.default_rng(seed)
            u = torch.from_numpy(rng.standard_normal((n,t,3))*3.)
            w = rng.integers(-524288,524289,(n,2*d))
            assert hash_tape(w)==meta['input']
            start = torch.from_numpy(w).double()/65536.
            source = model('prior')
            x = start
            for step in range(t):
                x = source.step_forward(x,u[:,step])
            x = (x.numpy()*65536.).astype(np.int64)
            assert hash_tape(x)==meta['endpoint']
            # No original tape, source block, source RNG or generation
            # identifier is supplied to the independent reader.
            b = model('deployed')
            m,_ = b.precompute_sequence_ops(u)
            coeff = m.numpy().transpose(1,2,0,3,4).reshape(t*4,n,d,d)
            restored,counts,flips = receiver.recover(x,coeff,code,msg)
            assert np.array_equal(restored,w)
            assert len(flips)==meta['nonzero']['shear']
            # Post-trial check only. Compare the two unrounded changes
            # at the same sender state after decoding is complete.
            state = w.copy()
            am,_ = source.precompute_sequence_ops(u)
            raw = am.numpy().transpose(1,2,0,3,4).reshape(t*4,n,d,d)
            bound = 0.
            seen = {}
            for j,(ma,mb) in enumerate(zip(raw,coeff,strict=True)):
                src = state[:,d:] if j%2 else state[:,:d]
                dst = state[:,:d] if j%2 else state[:,d:]
                za = (src[:,:,None]*ma).sum(axis=1)
                zb = (src[:,:,None]*mb).sum(axis=1)
                bound = max(bound,float(np.max(np.abs(za-zb))))
                delta = np.rint(zb)-np.rint(za)
                for i,k in np.argwhere(delta):
                    seen[int(i),j,int(k)] = int(delta[i,k])
                dst += np.rint(za).astype(np.int64)
            assert np.array_equal(state,x)
            assert seen=={(i,j,k):change for i,j,k,z,change,leaf in flips}
            wrong = sum(int((z-round(z))*change>=0) for i,j,k,z,change,leaf in flips)
            print('max displacement',bound,'wrong directions',wrong,'of',len(flips))
            if bound<.5:
                assert not wrong and all(abs(c)==1 for c in seen.values())
            table += counts
            first = meta['witness']['row']
            print(seed,n,'exact, first failure',first,[a for a in flips if a[0]==first])
        print(name,code,table.tolist())


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    verify()
