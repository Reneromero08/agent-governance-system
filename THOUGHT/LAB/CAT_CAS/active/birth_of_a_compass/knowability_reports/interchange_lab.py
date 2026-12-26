"""Native V4 observations and verified V5 deployment. Only the judge sees both executions.

FRAME: readout
OFF-FRAME: cross-generation behavioral equivalence in software
CARRIER: catalytic_tape
REPRO: bash interchange.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an experiment for checking reversible model deployment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied trace interface, no hardware or general equivalence claim
"""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from kinetic_bank import (HoloDriveV5, CatOSHoloV5Vault, check, encode,
                          fingerprints, EigenBuddyV4, SpeculativeTapeSession)
from formalgen.lean_certifier import certify_lean_source
from EIGEN_HOLO.eigen_buddy.core import eigen_buddy_v4 as core
from EIGEN_HOLO.eigen_buddy.core import nonabelian_v3 as quant
import holo_drive_v5_bridge as bridge
from EIGEN_HOLO.holo.container import holo_v5 as storage
import interchange as alg

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[3]
sys.path.insert(0,str(LAB))
from AGENTS.cat_chat.buddy_pair import pair_models as channel

FILE = HERE/'interchange.holo'
NONCE = b'compass-089-demo'
UNIT = 65536.


def sha(data):
    return sha256(data).hexdigest()


def certificate():
    r = certify_lean_source((HERE/'Interchange.lean').read_text())
    check(r.passed and r.status=='lean_kernel_verified',r.compiler_output)
    return [r.certificate_sha256,r.compiler_output]


def transport(fields,seed):
    a,b = channel.make_j_frame(seed),channel.make_j_frame(seed+1)
    data = np.zeros((1,32))
    data[0,:len(fields)] = fields
    wire = channel.cap_j_vector(torch.tensor(data@a)).numpy()
    cross = wire@(a.T@b)@b.T
    check(wire.nbytes==256 and np.max(np.abs(data-cross))<1e-3,'wire precision')
    received = np.rint(cross).astype(np.int64).flatten().tolist()[:len(fields)]
    check(received==fields,'relay altered program')
    return received,wire.tobytes().hex()


class Depot:
    def __init__(self,mode):
        self.live = mode=='score'
        if self.live:
            check(not FILE.exists(),'occupied bank')
            drive = HoloDriveV5.create(FILE,tenant_id=5,master_nonce=NONCE)
            drive.close()
        self.inventory = {}

    def open(self):
        return HoloDriveV5.mount(FILE,master_nonce=NONCE,full_audit=True)[0]

    def register(self,name,model,score):
        drive = self.open()
        try:
            if self.live:
                origin = drive.generation+1
                drive.put_state_dict(name,model.state_dict())
                drive.put_slot(name,'prior',encode(origin))
                drive.put_slot(name,'brain_meta_json',encode(dict(val_score=float(score))))
                drive.commit(note='lossless prior '+name)
                check(drive.generation==origin,'prior generation')
            else:
                origin = json.loads(drive.get_slot(name,'prior'))
        finally:
            drive.close()
        vault = CatOSHoloV5Vault(FILE,name,NONCE)
        initial = deepcopy(model)
        info = vault.cold_mount_into(initial,generation=origin)
        check(fingerprints(initial)==fingerprints(model),'lossless tensors')
        self.inventory[name] = dict(prior=origin,initial=fingerprints(initial),
                                    tensors=info['n_tensors_loaded'])
        return initial,vault

    def load(self,name,vault,model,score,promote):
        if self.live:
            outcome = vault.try_promote(model,float(score),0.,min_margin=1e-8,
                                        note='evidence '+name)
            check(outcome['promoted']==promote,'unexpected promotion')
        live = deepcopy(model)
        info = vault.cold_mount_into(live)
        prior = self.inventory[name]['prior']
        if self.live:
            check(info['hfs5_generation']==prior+int(promote),'generation jump')
        self.inventory[name].update(deployed=prior+int(promote),promoted=bool(promote),
                                    loaded=fingerprints(live))
        return live

    def seal(self,body):
        payload = encode(body)
        if self.live:
            drive = self.open()
            try:
                drive.put_slot('interchange','policy',payload)
                drive.commit(note='portable measurement and selection')
            finally:
                drive.close()
        drive = self.open()
        try:
            data = drive.get_slot('interchange','policy')
            check(data==payload,'program recovery')
            return json.loads(data),sha(data)
        finally:
            drive.close()


def same(x,y):
    return (x.contiguous().view(torch.int64)==y.contiguous().view(torch.int64)).all(dim=1)


def trace(block,w,u):
    # Record exactly the scalar operands of step_forward, validating the
    # reconstruction against its public implementation independently.
    state = list(w.chunk(2,dim=1))
    rows = []
    for step,mat in enumerate(block.shear_blocks(u)):
        active = step%2
        src,dst = state[active],state[1-active]
        dot = torch.bmm(src.unsqueeze(1),mat).squeeze(1)
        q = block._quant(dot)
        rows.append(torch.stack([dot*UNIT,q*UNIT,src.norm(dim=1,keepdim=True).expand_as(q),
            dst*UNIT,u.norm(dim=1,keepdim=True).expand_as(q),mat.norm(dim=1)],dim=0))
        state[1-active] = dst+q
    return torch.cat(state,dim=1),torch.cat(rows,dim=2).numpy().reshape(6,-1,alg.WIDTH,16)


class Source:
    def __init__(self,seed,n,kind):
        torch.random.default_generator.manual_seed(seed)
        self.seed = seed
        self.group = 'block'+str(seed)
        self.a = core.ContinuousShearSL4BlockV4(3,d_half=4,hid_dim=12,use_translation=False,
            unitary_cayley=kind!='ordinary',unitary_mode='analytic_2x2' if kind=='analytic' else 'euler4').eval()
        rng = np.random.default_rng(seed)
        count = n*alg.WIDTH
        self.u = torch.from_numpy(rng.standard_normal((count,3))*3.)
        self.w = torch.from_numpy(rng.integers(-524288,524289,size=(count,8))).double()/UNIT
        self.ax = self.a.step_forward(self.w,self.u)
        mirror,self.columns = trace(self.a,self.w,self.u)
        check(same(self.ax,mirror).all().item(),'telemetry mismatch')
        check(same(self.w,self.a.step_inverse(self.ax,self.u)).all().item(),'source undo')
        check((~same(self.w,self.ax)).all().item(),'source disturbance')
        self.receipt = dict(seed=seed,inputs=sha(self.w.numpy().tobytes()+self.u.numpy().tobytes()),
                            telemetry=sha(self.columns.tobytes()),sender=sha(self.ax.numpy().tobytes()))

    def judge(self,depot):
        old,vault = depot.register(self.group,self.a,-1)
        b = depot.load(self.group,vault,self.a,1.,True)
        check(fingerprints(b)==fingerprints(deepcopy(self.a).float().double()),'stored model')
        held = old.step_forward(self.w,self.u)
        noise = int((~same(held,self.ax)|~same(old.step_inverse(held,self.u),self.w)).sum())
        bx = b.step_forward(self.w,self.u)
        redo = b.step_forward(self.w,self.u)
        check(same(bx,redo).all().item() and same(self.ax,self.a.step_forward(self.w,self.u)).all().item(),
              'non-repeatable witness')
        check(same(self.w,b.step_inverse(bx,self.u)).all().item(),'receiver undo')
        x = b.step_inverse(self.ax,self.u)
        check(same(b.step_forward(x,self.u),self.ax).all().item(),'inverse on foreign output')
        bad = ~same(bx,self.ax)
        check(torch.equal(~same(x,self.w),bad),'cross versus direct')
        check(same(self.w,self.a.step_inverse(self.ax,self.u)).all().item(),'return')
        # Additional diagnostic attribution. The first unequal rounded
        # scalar must come from different cells on a common input state.
        aux,t = trace(b,self.w,self.u)
        check(same(aux,bx).all().item(),'receiver trace')
        delta = (self.columns[1]!=t[1]).reshape(-1,16)
        check((~bad.numpy() | delta.any(axis=1)).all(),'missing split')
        self.receipt.update(noise=noise,receiver=sha(bx.numpy().tobytes()),cross=sha(x.numpy().tobytes()),
            local_undo=int(len(self.w)),same_final_after_split=int((delta.any(axis=1)&~bad.numpy()).sum()),
            full_count=int(bad.sum()),first_shear=np.bincount(delta[bad.numpy()].argmax(axis=1)//4,
                                                            minlength=4).tolist())
        if bad.any():
            i = int(torch.nonzero(bad)[0,0])
            self.receipt['example'] = self.example(i,bx,x,t)
        return bad.numpy().reshape(-1,alg.WIDTH)

    def example(self,i,bx,x,t):
        group,pos = divmod(i,alg.WIDTH)
        j = int(np.flatnonzero(self.columns[1,group,pos]!=t[1,group,pos])[0])
        return dict(row=i,where=j,z_a=float(self.columns[0,group,pos,j]),z_b=float(t[0,group,pos,j]),
                    w=(self.w[i]*UNIT).tolist(),a=(self.ax[i]*UNIT).tolist(),
                    b=(bx[i]*UNIT).tolist(),cross=(x[i]*UNIT).tolist())
