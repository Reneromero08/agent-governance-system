"""Freeze native full-precision sources separately from their FP32 CatOS deployments.

FRAME: readout
OFF-FRAME: exact loan return across a CatOS model change
CARRIER: catalytic_tape
REPRO: bash recoup.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a learned failure measurement into a portable recovery experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied trace and coding interface, no hardware or space bound
"""
import json
import math
import os
from copy import deepcopy

import numpy as np
import torch

import interchange_lab as previous
from interchange_lab import (HERE,LAB,sha,check,encode,fingerprints,
                             HoloDriveV5,CatOSHoloV5Vault,channel,core)
import recoup

FILE = HERE/'recoup.holo'
NONCE = b'compass-090-demo'
PARENT = '03fefd3927da66098db05ec9d4ecfd02ef0b399a7e62a4abd32843492e0c7116'


def inherited():
    check(sha(previous.FILE.read_bytes())==PARENT,'prior changed')
    drive,_ = HoloDriveV5.mount(previous.FILE,master_nonce=previous.NONCE,full_audit=True)
    try:
        return json.loads(drive.get_slot('interchange','policy'))['words']
    finally:
        drive.close()


def send(policy,seed):
    data = recoup.pack(policy)
    numbers = [int.from_bytes(data[i:i+5],'little') for i in range(0,160,5)]
    a = channel.make_j_frame(seed)
    signal = torch.from_numpy(np.asarray(numbers,dtype=np.float64)@a).reshape(1,32)
    frame = channel.cap_j_vector(signal).numpy().astype('<f8').tobytes()
    check(len(frame)==256,'channel length')
    return frame


def receive(frame,seed):
    a,b = channel.make_j_frame(seed),channel.make_j_frame(seed+1)
    incoming = np.frombuffer(frame,dtype='<f8')
    result = incoming@(a.T@b)@b.T
    check(np.max(np.abs(result-np.rint(result)))<.125,'unstable frame')
    data = b''.join(int(x).to_bytes(5,'little') for x in np.rint(result))
    return recoup.unpack(data)


def make_block(mode,d):
    return core.ContinuousShearSL4BlockV4(3,d_half=d,hid_dim=12,use_translation=False,
           unitary_cayley=mode!='ordinary',unitary_mode='analytic_2x2' if mode=='analytic' else 'euler4').eval()


def sample(a,mode,d):
    # No shared initialization seed for the trainable random values.
    scale = (.18/math.sqrt(12) if mode=='analytic' else
             (.12 if mode=='euler' else .04)/math.sqrt(12*d))
    for name,p in a.named_parameters():
        if name.endswith('2.bias'):
            check(torch.count_nonzero(p).item()==0,'last bias')
            continue
        bits = np.frombuffer(os.urandom(8*p.numel()),dtype='<u8')>>12
        h = torch.from_numpy((bits.astype(np.float64)+.5)/2**52).reshape(p.shape)*2-1
        p.copy_(h/math.sqrt(3) if '.0.' in name else torch.erfinv(h)*math.sqrt(2)*scale)
        check(torch.isfinite(p).all().item(),'bad capture')


def mount(generation=None):
    return HoloDriveV5.mount(FILE,master_nonce=NONCE,generation=generation,full_audit=True)[0]


class Archive:
    def __init__(self,mode):
        self.live = mode=='score'
        if self.live:
            check(not FILE.exists(),'existing archive')
            HoloDriveV5.create(FILE,tenant_id=5,master_nonce=NONCE).close()

    def slot(self,name,payload):
        if self.live:
            disk = mount()
            try:
                disk.put_slot('recoup',name,payload)
                disk.commit(note='freeze '+name)
            finally:
                disk.close()
        disk = mount()
        try:
            body = disk.get_slot('recoup',name)
            check(body==payload,'remount '+name)
            return body
        finally:
            disk.close()

    def capture(self,seed,mode,d,preflight):
        key = 'block'+str(seed)
        torch.random.default_generator.manual_seed(seed)
        a = make_block(mode,d)
        vault = CatOSHoloV5Vault(FILE,key,NONCE)
        disk = mount()
        try:
            if self.live:
                sample(a,mode,d)
                prior = disk.generation+1
                disk.put_state_dict(key,a.state_dict())
                disk.put_slot(key,'origin',encode(prior))
                disk.put_slot(key,'brain_meta_json',encode(dict(val_score=-1.)))
                disk.commit(note='capture '+key)
                check(disk.generation==prior,'prior index')
            else:
                prior = json.loads(disk.get_slot(key,'origin'))
        finally:
            disk.close()
        if self.live:
            w,u = preflight
            x = w
            for h in u:
                x = a.step_forward(x,h)
            for h in reversed(u):
                x = a.step_inverse(x,h)
            err = float((w-x).abs().max())
            result = vault.try_promote(a,float(err==0.),err,min_margin=1e-8,note='remount '+key)
            check(result['promoted'] and result['generation']==prior+1,'deploy')
        original = make_block(mode,d)
        vault.cold_mount_into(original,generation=prior)
        if self.live:
            check(fingerprints(original)==fingerprints(a),'changed weights')
        b = make_block(mode,d)
        vault.cold_mount_into(b,generation=prior+1)
        check(fingerprints(deepcopy(original).float().double())==fingerprints(b),'wire precision')
        return original,b,dict(prior=prior,deployed=prior+1,source=fingerprints(original),
                                recipient=fingerprints(b))


def random_parameters(block):
    return [p for k,p in block.named_parameters() if not k.endswith('2.bias')]


def precision_bytes(a,b):
    raw = np.concatenate([p.numpy().ravel() for p in random_parameters(a)]).astype('<f8')
    ref = np.concatenate([p.numpy().ravel() for p in random_parameters(b)]).astype('<f8')
    diff = raw.view('<i8')-ref.view('<i8')
    if (np.abs(diff)>=2**29).any():
        return b'R'+raw.tobytes()
    chunks = ((diff[:,None] >> np.arange(30))&1).astype('uint8')
    return b'D'+np.packbits(chunks,bitorder='little').tobytes()


def restore_precision(msg,b,mode,d):
    # The architecture supplies the deterministic orthogonal basis and
    # final zeros. Only trainable nonconstant entries are transported.
    a = make_block(mode,d)
    ref = np.concatenate([p.numpy().ravel() for p in random_parameters(b)]).astype('<f8')
    if msg[:1]==b'D':
        bits = np.unpackbits(np.frombuffer(msg[1:],dtype='uint8'),bitorder='little')
        vals = bits[:len(ref)*30].reshape(-1,30) @ (1<<np.arange(30))
        vals[vals>=2**29] -= 2**30
        raw = (ref.view('<i8')+vals).view('<f8')
    else:
        raw = np.frombuffer(msg[1:],dtype='<f8')
    off = 0
    for p in random_parameters(a):
        n = p.numel()
        p.copy_(torch.from_numpy(raw[off:off+n].copy()).reshape(p.shape))
        off += n
    check(off==len(raw),'wrong parameter count')
    return a
