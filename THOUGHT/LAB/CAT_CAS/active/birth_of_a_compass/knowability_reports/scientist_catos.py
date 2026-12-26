"""Host adapter for the unmodified CatOS v4.2 executable bank.

FRAME: readout
OFF-FRAME: binary response reconstruction on archived software experiments
CARRIER: software_orbit
REPRO: bash scientist.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a transferable experimental policy from contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: black-box queries, supplied grammar and symbolic offline check
"""
from hashlib import sha256
from pathlib import Path
import sys

V4 = Path(__file__).resolve().parents[1] / "neon_compass_aids/catos/v4"
sys.path.insert(0, str(V4 / "python"))

import holo_drive_v4 as hv
import eigen_holo_os_v41 as os41
from ckr_sandbox_v42 import ExecutableTenant5BankV42
from formalgen_gate_v41 import FormalGenGateV41
from formalgen.lean_certifier import pinned_lean_version


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Instruments:
    def __init__(self, work):
        work.mkdir(parents=True, exist_ok=False)
        self.path = work / "scientist.holo"
        self.torus = hv.TorusV4Plugin(hv.build_torus_v4_plugin(work))
        self.ckr = os41.CkrSchedPlugin(os41.build_ckr_sched_plugin(work))
        gate = FormalGenGateV41()
        receipt = gate.certify_chain(["cat_cas_xor_tape", "holo_borrow_return"])
        if not receipt['certified']:
            raise RuntimeError(str(receipt))
        self.fg = receipt['receipt_hash']
        self.details = dict(lean=pinned_lean_version(), chain={k:v for k,v in receipt.items()
                            if k != 'wall_seconds'}, members={
                            k:{a:v[a] for a in ('lean_scope','lean_status','receipt_hash')}
                            for k,v in gate.certified_receipts.items()})
        self.bank = ExecutableTenant5BankV42(self.path, self.torus, self.ckr)
        self.seals = {}

    def save(self, name, source):
        inst = self.bank.compile_instrument(name, "compass085", source, (), self.fg)
        self.seals[name] = (sha256(source.encode('ascii')).hexdigest(), inst.provenance_sha256)

    def reopen(self):
        self.bank.close()
        self.bank = ExecutableTenant5BankV42.mount_existing(self.path, self.torus, self.ckr)
        if self.seals != {v.name:(v.code_sha256,v.provenance_sha256)
                          for v in self.bank.instruments.values()}:
            raise RuntimeError("Bank differs after remount")

    def query(self, p, k, d, sham=False):
        obs = dict(state=(p,k,d))
        if sham:
            obs['inert'] = 9876
        return self.bank.execute('experiment', None, obs)[0]['take']

    def answer(self, name, x, sham=False):
        obs = dict(x=x)
        if sham:
            obs['inert'] = 9876
        return self.bank.execute(name, None, obs)[0]['error']
