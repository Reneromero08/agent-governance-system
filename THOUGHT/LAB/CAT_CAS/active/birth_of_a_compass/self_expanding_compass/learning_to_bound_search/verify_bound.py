"""Verify the price and cutoff theorem with FormalGen and Lean.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite
"""
from sys import argv
from journal import HERE,digest,emit,check
from CAT_CAS._lib.compass_verification import proof
from FORMALGEN.formalgen import extract_locked_skeleton,verify_repair_preserves_lock

SOURCE = '9b2d1dc4cbc36bd0aa2d3ff83e77139ea9983523bf7112f7a2c66bd4759a1e65'


def test(mode):
    path = HERE/'Cut.lean'
    src = path.read_text()
    skeleton,lock = extract_locked_skeleton(src)
    check(digest(path.read_bytes())==SOURCE and skeleton.count('PROOF_SLOT:')==3,'Statement changed')
    check(verify_repair_preserves_lock(skeleton,src)[0],'Skeleton mismatch')
    check(not verify_repair_preserves_lock(skeleton,src.replace('theorem prune','theorem changed'))[0],
          'Statement change admitted')
    result = proof(path,['Cut.monotone','Cut.safe','Cut.prune'])
    check(result['sha256']==SOURCE and result['status']=='lean_kernel_verified','Missing kernel check')
    emit('kernel.json',mode,dict(lock=lock,theorem=result,tamper_rejected=True))


if __name__=='__main__':
    test(argv[1])
