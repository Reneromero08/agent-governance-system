"""Reopen the new observation order and lock its two logical obligations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_spare.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to spend a short remaining query budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded residual inquiries in the noiseless overlap game
"""
from sys import argv
from evidence import check,digest,ident,seal,ROOT
from stop_cold import fifteen,FIFTEEN
from reborn import recover,audit
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock

SIXTEEN = 'd46fe8376463aa8fc9647f2647f75b9d0d1f9a0134ef42f1570b7d009822c2ce'
FIT16 = '0d10948a14cdfb2fc32a8454534c6cdf72c23809490d70d39ae8b15d961f9c8d'
LAW = '7d334208e29a9fdd9814348f48e254c55bdb0f977d4030811a18f4dced9a3674'


def sixteen():
    return recover(16,SIXTEEN,FIFTEEN)


def main(mode):
    report = audit(16,SIXTEEN,FIFTEEN,'short_fit.holo',FIT16,fifteen)
    _,code = sixteen()
    check(code[-1]==[5,0,5] and code[-2]==[17,0,2] and
          code[-3]==[5,8,0,1,1,0],'Unexpected observer')
    path = ROOT/'Omit.lean'
    text = path.read_text()
    skeleton,lock = extract_locked_skeleton(text)
    check(digest(text.encode())==LAW and skeleton.count('PROOF_SLOT:')==2 and
          verify_repair_preserves_lock(skeleton,text)[0] and not verify_repair_preserves_lock(
          skeleton,text.replace('rest : '+chr(172)+' positive','rest : positive'))[0],
          'Changed condition')
    record = proof(path,['Omit.one','Omit.several'])
    check(record['status']=='lean_kernel_verified' and record['sha256']==LAW,'Proof failed')
    print(code[-1],record['status'],flush=True)
    seal('retention16.holo',mode,dict(audit=report,reader=ident(code),lock=lock,report=record))


if __name__=='__main__':
    main(argv[1])
