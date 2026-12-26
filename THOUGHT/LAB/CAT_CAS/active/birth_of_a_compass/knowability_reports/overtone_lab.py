"""Production CatOS coefficients, CAT_CHAT wire, continuous EigenBuddy observations and controls.

FRAME: readout
OFF-FRAME: numerical spectral returns on CatOS and EigenBuddy
CARRIER: software_orbit
REPRO: bash overtone.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an internal operation between unfinished searches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: investigator supplies grammar and scalar readout, no hardware claim
"""
from dataclasses import asdict
from hashlib import sha256
import json
from math import log
from pathlib import Path
import sys

import numpy as np
import torch

from kinetic_bank import check, encode, HoloDriveV5
from formalgen.lean_certifier import certify_lean_source, pinned_lean_version
from EIGEN_HOLO.eigen_buddy.core.eigen_buddy_v4 import ContinuousShearSL4BlockV4
import overtone as learner

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[3]
sys.path[:0] = [str(LAB),str(LAB/'CAT_CAS/active/riemann_holtz_2612')]
from AGENTS.cat_chat.buddy_pair import pair_models as channel
import prime_phase_forms as ppf

NONCE = b'compass-088-demo'
PATH = HERE/'overtone.holo'


def certify():
    result = certify_lean_source((HERE/'Overtone.lean').read_text())
    check(result.passed and result.status=='lean_kernel_verified',result.compiler_output)
    return dict(version=pinned_lean_version(),**asdict(result))


def seal(mode, payload):
    if mode=='score':
        check(not PATH.exists(),'fresh bank required')
        drive = HoloDriveV5.create(PATH,tenant_id=5,master_nonce=NONCE)
        try:
            drive.put_slot('overtone','program',encode(payload))
            drive.commit(note='partial transfer and error dynamics')
        finally:
            drive.close()
    drive,_ = HoloDriveV5.mount(PATH, master_nonce=NONCE, full_audit=True)
    try:
        recovered = drive.get_slot('overtone','program')
        check(recovered==encode(payload),'changed bank')
        return json.loads(recovered),sha256(recovered).hexdigest()
    finally:
        drive.close()


def sources():
    pp,_,rs,fourth = ppf.coefficients(3000)
    roots = sorted(n for n in pp if pp[n]==n)[:16]
    return [[(rs[p]/log(p),fourth[p**d]/log(p)) for p in roots[a:a+8]]
            for d,a in [(1,0),(2,8)]]


def send(op, seed):
    data = np.zeros(32)
    data[:len(op)+1] = [len(op),*op]
    a,b = channel.make_j_frame(seed),channel.make_j_frame(seed+1)
    wire = channel.cap_j_vector(torch.tensor(data@a).view(1,32)).numpy()
    v = (wire@(a.T@b)@b.T).flatten()
    check(np.max(np.abs(v-np.rint(v)))<1e-9 and wire.nbytes==256,'channel error')
    decoded = np.rint(v).astype(int).tolist()
    check(decoded[1:1+decoded[0]]==list(op),'field corruption')
    return decoded[1:1+decoded[0]],wire.tobytes().hex()


@torch.no_grad()
def panel(seed,calibration=False):
    driven = seed==102088
    torch.random.default_generator.manual_seed(seed)
    rng = np.random.default_rng(seed)
    block = ContinuousShearSL4BlockV4(3,d_half=1,hid_dim=12,unitary_cayley=True,
                unitary_mode='analytic_2x2',use_translation=False).eval()
    sizes = [2]*8 if calibration else [k for k in (1,2,3) for _ in range(32)]
    total = sum(sizes)*(1+int(driven))
    u = torch.from_numpy(rng.normal(0.,5.,size=(total,3)))
    raw = block.batched_matrices(u).numpy()
    tape = channel.q16_tapes(total,2,4.,seed+23)
    dirty = block.step_forward(tape,u)
    restored = block.step_inverse(dirty,u)
    check(torch.equal(tape,restored) and not torch.equal(tape,dirty),'tape mismatch')
    matrices = raw[::2] @ raw[1::2] @ np.array([[1.,0.],[0.1,1.]]) if driven else raw
    defect = float(np.max(np.abs(np.linalg.det(matrices)-1)))
    check(defect<1e-10,'bad determinant')
    batches, offset = [],0
    for n in sizes:
        batches.append(matrices[offset:offset+n])
        offset += n
    if not calibration:
        batches = [batches[i] for i in rng.permutation(len(batches))]
    return batches,dict(blocks=total,max_det_error=defect,
                        restored=total,tape_digest=channel.tape_sha256_q16(restored))


def sensor(batch,t):
    powered = np.linalg.matrix_power(batch,1 << t)
    return float(np.mean(np.trace(powered,axis1=-2,axis2=-1)**2))


def terms(x,y):
    return [x**i*y**(d-i) for d in range(5) for i in range(d+1)]


def regress(rows):
    a = np.array([terms(x,y) for x,y,_ in rows])
    return np.linalg.lstsq(a,np.array([r[2] for r in rows]),rcond=None)[0].tolist()


def lag(weights,x,y):
    out = []
    for j in range(3):
        x,y = y,sum(a*b for a,b in zip(terms(x,y),weights))
        out.append(y)
    return 2,out[0],out[2]


def expert(x,y):
    # Derive the two latent readings from their mean and spread.
    radius = np.sqrt(max(0.,y-(x-2)**2))
    v = np.array([x-radius,x+radius])
    def ahead(n):
        w = v
        for _ in range(n):
            w = (w-2)**2
        return float(np.mean(w))
    return 2,ahead(2),ahead(4)


def triple(x,y,z):
    a = x-2.
    var = y-a*a
    if abs(a)<1e-12 or var<0:
        return None
    moment = (z-(y-2)**2-4*a*a*var-0.5*var*var)/(4*a)
    roots = np.roots([1.,0.,-1.5*var,-moment])
    if np.max(np.abs(roots.imag))>1e-7:
        return None
    values = roots.real+x
    if min(values)<-1e-7:
        return None
    for j in range(4):
        values = (values-2)**2
    return float(np.mean(values))
