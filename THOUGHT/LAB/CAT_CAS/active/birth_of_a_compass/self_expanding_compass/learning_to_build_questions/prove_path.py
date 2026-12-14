"""Lock the general cost claim and match its signs to the learned price.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_path.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict the cost of rewriting an inherited question tree
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from sys import argv
from probe_history import ROOT,check,load,emit,digest
from CAT_CAS._lib.compass_verification import proof
from FORMALGEN.formalgen import extract_locked_skeleton, verify_repair_preserves_lock

TRIAL = '40ab97d7c40c6421476777f5a4753ea7820473b1de9d75c2821e48e56a5d9941'
PIN = 'cc24b506e0292625f728eb3584bf4b7ae87c048689b847fe5bb7f20ad8fc1852'


def prove(mode):
    data = load('training5.holo',TRIAL)
    check([k-1 for k in data['code'][:5]]==[1,-1,0,0,0],'Wrong correction')
    path = ROOT/'Promotion.lean'
    src = path.read_text()
    skeleton,lock = extract_locked_skeleton(src)
    check(digest(path.read_bytes())==PIN and skeleton.count('PROOF_SLOT:')==4,'Unpinned')
    check(verify_repair_preserves_lock(skeleton,src)[0] and
          not verify_repair_preserves_lock(skeleton,src.replace('volume t < savings t','volume t \u2264 savings t'))[0],
          'No mutation control')
    names = ['Promotion.'+s for s in ('split','conserve','promote','pays')]
    status = proof(path,names)
    check(status['status']=='lean_kernel_verified' and status['sha256']==PIN,'Not verified')
    emit('proof5.holo',mode,dict(trial=TRIAL,proof=status,lock=lock,matched=True))


if __name__=='__main__':
    prove(argv[1])
