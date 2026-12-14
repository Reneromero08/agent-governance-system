"""Authenticate the exact threshold, operation and score verified by Lean.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_stop.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a safe stopping rule for composite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from sys import argv
from probe_history import ROOT,digest,load,emit,check
from CAT_CAS._lib.compass_verification import proof
from FORMALGEN.formalgen import extract_locked_skeleton,verify_repair_preserves_lock

PIN = '8577f8c3a7415f993597ea2c3fe836f735bf6eedac94af7905939d9fa5c81ca5'
TRIAL = '213b826752d7f24ec7df3694a534ab088262b66602cbbb35d0f2e9cd0ba6b3cd'


def prove(mode):
    data = load('training6.holo',TRIAL)['policy']
    check([x-3 for x in data['edit']]==[2,1,1] and data['boolean']==14 and
          sum(data['split'][:2])==1,'Unverified semantics')
    path = ROOT/'Stopping.lean'
    src = path.read_text()
    skeleton,lock = extract_locked_skeleton(src)
    check(digest(path.read_bytes())==PIN and skeleton.count('PROOF_SLOT:')==4,'Proof changed')
    check(verify_repair_preserves_lock(skeleton,src)[0] and
          not verify_repair_preserves_lock(skeleton,src.replace('2*k+1','2*k+2'))[0],
          'Unprotected threshold')
    status = proof(path,['Stopping.'+k for k in ('grows','delta','safe','sharp')])
    check(status['status']=='lean_kernel_verified' and status['sha256']==PIN,'Kernel')
    emit('proof6.holo',mode,dict(proof=status,lock=lock,program=data['edit'],trial=TRIAL))


if __name__=='__main__':
    prove(argv[1])
