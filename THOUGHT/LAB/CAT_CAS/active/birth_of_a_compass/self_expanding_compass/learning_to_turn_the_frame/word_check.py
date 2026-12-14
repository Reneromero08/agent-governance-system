"""Verify the learned transition and the certificate for a permanent alias.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations
"""
from sys import argv
from carry import ROOT,digest,seal,check
from CAT_CAS._lib.compass_verification import proof
from FORMALGEN.formalgen import extract_locked_skeleton,verify_repair_preserves_lock

PIN = 'f0e5bd5b6e91f717e09d248f561936dbc2976fd3a2dfccdf0d0f4c7597374a24'


def run(mode):
    path = ROOT/'Views.lean'
    src = path.read_text()
    skeleton,lock = extract_locked_skeleton(src)
    check(digest(path.read_bytes())==PIN and skeleton.count('PROOF_SLOT:')==2,'Statement changed')
    check(verify_repair_preserves_lock(skeleton,src)[0],'Skeleton mismatch')
    check(not verify_repair_preserves_lock(skeleton,src.replace('w.length \u2264','w.length <'))[0],
          'Statement change admitted')
    result = proof(path,['Views.exactWord','Views.indistinguishable'])
    check(result['sha256']==PIN and result['status']=='lean_kernel_verified','Missing kernel check')
    seal('kernel.holo',mode,dict(lock=lock,theorem=result,tamper_rejected=True))


if __name__=='__main__':
    run(argv[1])
