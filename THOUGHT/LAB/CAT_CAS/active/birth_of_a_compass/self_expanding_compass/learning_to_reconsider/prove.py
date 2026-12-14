"""Authenticate the obstruction, the acquired comparisons and Lean's statements.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B reproduce.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise inherited search from its own unresolvable branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous incidence tables with a supplied joint actuator
"""
import re
from sys import argv
from archive import HERE,load,check,digest,emit
from CAT_CAS._lib.compass_verification import proof
from FORMALGEN.formalgen import extract_locked_skeleton,verify_repair_preserves_lock

DEV = 'a0668484c284d43ad1372e719040512444eb5bcad8c682e694dd6f91a4f83c4d'
PIN = 'd2bf5a6ad5b66e97908ed2c3d9fbf45d1b91f4f0911b1ae51f3bdc4da35f4d0d'


def prove(mode):
    d = load('development.holo',DEV)['main']
    check([c[2:4] for c in d['edits']]==[[3,8],[3,8]],'Unexpected comparison')
    stuck, = d['open']
    cols = [sum(v<<i for i,v in enumerate(c)) for c in stuck['t']]
    path = HERE/'Reject.lean'
    src = path.read_text()
    claim = src.split('def locked : List Nat := [')[1].split(']')[0]
    check(stuck['d']==4 and len(stuck['t'][0])==16 and
          cols==list(map(int,re.findall(r'\d+',claim))),'Other device')
    skeleton,lock = extract_locked_skeleton(src)
    check(digest(path.read_bytes())==PIN and skeleton.count('PROOF_SLOT:')==5,'Wrong statements')
    check(verify_repair_preserves_lock(skeleton,src)[0] and
          not verify_repair_preserves_lock(skeleton,src.replace('33299','33298'))[0],'Perturbation')
    status = proof(path,['Reconsider.'+s for s in ('grow','reject','gap','unavailable','preserve')])
    check(status['status']=='lean_kernel_verified' and status['sha256']==PIN,'Kernel')
    emit('proof.holo',mode,dict(development=DEV,lock=lock,proof=status,columns=cols))


if __name__=='__main__':
    prove(argv[1])
