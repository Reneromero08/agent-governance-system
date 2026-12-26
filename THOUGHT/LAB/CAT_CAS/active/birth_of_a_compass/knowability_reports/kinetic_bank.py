"""V5 HoloDrive storage, evidence-gated EigenBuddy fitting and tape rollback.

FRAME: readout
OFF-FRAME: binary response reconstruction on archived software experiments
CARRIER: software_orbit
REPRO: bash kinetic.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a transferable experimental policy from contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: black-box queries, supplied grammar and symbolic offline check
"""
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

V4 = Path(__file__).resolve().parents[1] / 'neon_compass_aids/catos/v4'
sys.path.insert(0, str(V4 / 'python'))
from holo_drive_v5_bridge import CatOSHoloV5Vault, HoloDriveV5
from EIGEN_HOLO.eigen_buddy.core.eigen_buddy_v4 import EigenBuddyV4, SpeculativeTapeSession
from formalgen_gate_v41 import FormalGenGateV41

NONCE = b'compass-086-demo'
GROUP = 'kinetic'


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')


def read_bank(path):
    return HoloDriveV5.mount(path, master_nonce=NONCE, full_audit=True)[0]


def fingerprints(model):
    return {k: sha256(v.detach().numpy().tobytes()).hexdigest() for k,v in model.state_dict().items()}


def substrate():
    result = FormalGenGateV41().certify_chain(['cat_cas_xor_tape', 'holo_borrow_return'])
    check(result['certified'], str(result))
    return result['receipt_hash']


class Bank:
    def __init__(self, path):
        self.path = path
        check(not path.exists(), 'Bank must be fresh')
        torch.random.default_generator.manual_seed(86086)
        self.model = EigenBuddyV4(3, d_half=4, hid_dim=12, out_dim=1).float().double().eval()
        self.tape = torch.randint(-65536, 65537, (1, 8)).double()/65536
        self.ready = False
        self.stats = dict(restored_examples=0)

    def deltas(self, rows):
        data = torch.tensor(rows, dtype=torch.float64).unsqueeze(1)
        initial = self.tape.repeat(len(rows), 1)
        tape = SpeculativeTapeSession(self.model, initial.clone(), verify_sha=True)
        result = tape.speculate_branch(data)
        check(result['restore_err'] == 0 and torch.equal(tape.w_live, initial), 'nonzero tape drift')
        self.stats['restored_examples'] += len(rows)
        return result['delta']

    @torch.no_grad()
    def predict(self, rows):
        return self.model.head(self.deltas(rows)).flatten().tolist()

    @torch.no_grad()
    def fit(self, observations):
        check(not self.ready and len(observations) == 20, 'train once')
        features, replies = zip(*observations)
        d = self.deltas(features).numpy()
        y = np.array(replies)
        avg = y[:12].mean()
        model = self.model
        model.head.weight.zero_()
        model.head.bias.fill_(float(np.float32(avg)))
        cold = float(np.mean((self.predict(features[12:])-y[12:])**2))
        initial = fingerprints(model)
        check(not self.path.exists(), 'occupied path')
        drive = HoloDriveV5.create(self.path, tenant_id=5, master_nonce=NONCE)
        try:
            drive.put_state_dict(GROUP, {k:v.float() for k,v in model.state_dict().items()})
            drive.put_slot(GROUP, 'brain_meta_json', encode({'val_score': -cold}))
            drive.commit(note='training mean')
            generation = drive.generation
        finally:
            drive.close()
        vault = CatOSHoloV5Vault(self.path, GROUP, NONCE)
        center = d[:12].mean(axis=0)
        z = d[:12]-center
        w = np.linalg.solve(z.T@z + .001*np.eye(z.shape[1]), z.T@(y[:12]-avg))
        model.head.weight.copy_(torch.from_numpy(w).float().view(1, -1))
        model.head.bias.fill_(float(np.float32(avg-center@w)))
        candidate = fingerprints(model)
        mse = float(np.mean((self.predict(features[12:])-y[12:])**2))
        decision = vault.try_promote(model, -mse, 0., min_margin=1e-8)
        ok = decision['promoted']
        check(ok == (cold-mse > 1e-8), 'promotion differs from rule')
        saved = candidate if ok else initial
        before = sha256(self.path.read_bytes()).digest()
        model.head.bias.fill_(1000.)
        bad = vault.try_promote(model, 1., 1., min_margin=1e-8)
        check(not bad['promoted'] and bad['reason'] == 'restore_failed'
              and sha256(self.path.read_bytes()).digest() == before, 'poison entered bank')
        vault.cold_mount_into(model, generation=generation)
        check(initial == fingerprints(model), 'lost initial generation')
        info = vault.cold_mount_into(model)
        check(saved == fingerprints(model), 'weight remount failed')
        self.stats.update(cold_mse=cold, new_mse=mse, promoted=ok, rejected=bad['reason'],
                          initial_generation=generation, head_generation=info['hfs5_generation'],
                          weights=saved, observed=list(replies))
        self.ready = True

    def seal(self, name, payload):
        raw = encode(payload)
        drive = read_bank(self.path)
        try:
            drive.put_slot(GROUP, name, raw)
            drive.commit(note='sealed ' + name)
        finally:
            drive.close()
        replay = fetch(self.path, name)
        check(encode(replay) == raw, 'program remount failed')
        return replay, sha256(raw).hexdigest()


def fetch(path, name):
    drive = read_bank(path)
    try:
        return json.loads(drive.get_slot(GROUP, name))
    finally:
        drive.close()
