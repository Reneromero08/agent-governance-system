"""Audit individual and joint transcripts without calling the controller or native inverse.

FRAME: readout
OFF-FRAME: identify the original tape batch within a declared finite model set
CARRIER: catalytic_tape
REPRO: bash audit_redial.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 generate a separating experiment from compatible histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer contract, no deployment or general identifiability claim
"""
import json
from pathlib import Path
from hashlib import sha256
from copy import deepcopy
import numpy as np
import torch

from audit_afterimage import author,run,inspect,digest
from kinetic_bank import HoloDriveV5

HERE = Path(__file__).resolve().parent
FILE = HERE/'redial.holo'
NONCE = b'compass-092-demo'


def mount(g=None):
    return HoloDriveV5.mount(FILE,master_nonce=NONCE,generation=g,full_audit=True)[0]


def load(row,kind):
    drive = mount(row[kind])
    try:
        sd = drive.load_state_dict_numpy('block'+str(row['seed']),zero_copy=False,verify=True)
        return {key:torch.from_numpy(value.copy()) for key,value in sd.items()}
    finally:
        drive.close()


def make(row,b):
    c = author(row)
    for key,param in c.named_parameters():
        param.copy_(b[key].double())
    models = [c]
    rng = np.random.default_rng(row['seed']+7000000)
    for _ in range(7):
        alt = deepcopy(c)
        for key,v in alt.named_parameters():
            if key=='shear_net.2.bias':
                assert torch.count_nonzero(v)==0
                continue
            f = b[key].numpy()
            z = f.astype('<f8')
            step = np.minimum(z-np.nextafter(f,np.float32(-np.inf)),np.nextafter(f,np.float32(np.inf))-z)
            signs = rng.choice([-1.,1.],v.numel()).reshape(z.shape)
            v.copy_(torch.from_numpy(z+signs*(.49*step)))
        models.append(alt)
    a = author(row)
    a.load_state_dict(load(row,'prior'))
    return models+[a]


def decode(raw,d):
    mat = np.linalg.qr(np.random.default_rng(177092).normal(size=(32,32)))[0]
    vec = np.frombuffer(bytes.fromhex(raw),dtype='<f8')@mat.T
    assert np.max(np.abs(vec-np.rint(vec)))<1.e-3
    ints = np.rint(vec).astype('<i8')
    assert 0<=ints[0]<64 and np.all(ints[d+1:]==0)
    return int(ints[0]),ints[1:1+d].copy()


def audit(row,plans):
    seed = row['seed']
    rng = np.random.default_rng(seed)
    h = list(torch.from_numpy(3*rng.standard_normal((64,3,3))).unbind(1))
    w = rng.integers(-524288,524289,(64,2*row['width']))
    b = load(row,'deployed')
    models = make(row,b)
    x = run(models[-1],h,w,False)
    assert digest(x)==row['endpoint'] and digest(w)==row['source_tape']
    originals = [inspect(m,b,h,x) for m in models]
    assert np.array_equal(originals[-1],w)
    assert [digest(v) for v in originals[:-1]]==row['tuples']
    assert len({v.tobytes() for v in originals})==9
    agreement = (w==originals[0]).all(axis=1)
    silent = agreement & (np.stack(originals[:-1])!=originals[0]).any(axis=(0,2))
    assert np.flatnonzero(silent).tolist()==row['silent'] and int(agreement.sum())==row['agree']
    matches = {}
    selected = {}
    for key,p in plans.items():
        which,ticks = decode(p['wire'],w.shape[1])
        cond = [v[which:which+1] for v in h]
        res = [run(m,cond,ticks[None,:],False)[0].tolist() for m in models]
        assert res[:8]==p['predictions'] and res[8]==row['checks'][key]['outside_reply']
        # All nine paired tuples have already been shown distinct.
        cert = [i for i in range(8) if res[:8].count(res[i])==1]
        assert row['checks'][key]['certified']==cert
        assert len(cert)==p['curve'][-1]
        ids = [i for i in range(8) if res[i]==res[8]]
        status = 'absent' if not ids else 'false' if len(ids)==1 else 'unresolved'
        assert status==row['checks'][key]['outside']
        matches[key] = ids
        if key=='learned':
            selected = dict(row=which,ticks=ticks.tolist(),reply=res[8],status=status)
            if ids:
                other = originals[ids[0]]
                diff = np.argwhere(w!=other)
                a,j = map(int,diff[0])
                selected.update(match=ids[0],wrong_coordinates=len(diff),
                                wrong_rows=int((other!=w).any(axis=1).sum()),
                                witness=[a,j,int(w[a,j]),int(other[a,j]),int(x[a,j])])
    joint = sorted(set.intersection(*(set(v) for v in matches.values())))
    return dict(seed=seed,matches=matches,learned=selected,intersection=joint,
                every_answer_familiar=all(matches.values()))


@torch.no_grad()
def main():
    report = json.loads((HERE/'redial_records.json').read_text())
    assert sha256(FILE.read_bytes()).hexdigest()==report['archive']
    drive = mount()
    try:
        for label,part in sorted(report['panels'].items()):
            summary = []
            for row in part['cases']:
                raw = drive.get_slot('recoup','redial-'+str(row['seed']))
                assert sha256(raw).hexdigest()==row['policy_hash']
                plans = json.loads(raw)
                assert plans==row['plans']
                item = audit(row,plans)
                summary.append(item)
                print(row['seed'],item['matches']['learned'],item['intersection'],
                      item['every_answer_familiar'],flush=True)
            for key in part['curves']:
                assert part['counts'][key]==sum(len(r['checks'][key]['certified']) for r in part['cases'])
            print(label,'verified',len(summary),'batches, first witness',summary[0]['learned'])
    finally:
        drive.close()


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    main()
