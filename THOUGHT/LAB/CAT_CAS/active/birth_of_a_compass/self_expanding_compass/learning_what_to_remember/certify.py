"""Cold replay. Match every learned inference to the applicable proof conditions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B play.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to change which histories can share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous panels with binary calibration feedback
"""
from itertools import product
from sys import argv
from evidence import check,seal,take,digest,ROOT,ident
from reborn import audit,eleven,recover,ELEVEN
from inference import FORMS,decode,infer
from veto import compile_test
from decision_cold import proof,extract_locked_skeleton,verify_repair_preserves_lock

TWELVE = '74cccb7a875318f4103a52942584ef0f4d7a22c919f1b147da89506bd9e62fdd'
FIT12 = 'b2d1ffd9481cc78476f1f5bf9e47d5e9fc3b0f39a49e20083b8f7c8a9108f793'
LAW = '4c0e4a383e765f2ae2db6db9b24c05e42c86aae6d11489ab8f798bfba76492b3'


def twelve():
    return recover(12,TWELVE,ELEVEN)


def expected(x,y,a,b,bit):
    if {x,y}=={a,b}:
        return 1<<bit
    if bit and x==y and x in (a,b):
        return 2
    if not bit and a==b and a in (x,y):
        return 1
    return 3


def check_law(code):
    veto,merge,program = code[-3:]
    check(veto==[7,8] and merge[:3]==[6,1,0] and merge[5]==3,'Different conflict structure')
    test = compile_test(veto,merge[:3])
    check(all(bool(test>>m&1)==(m&6!=6) for m in range(16)),'Compilation mismatch')
    expect = [[expected(*pattern,z) for z in (0,1)] for pattern in FORMS]
    data = take('trials.holo',FIT12)['event']
    check(infer(data['development'])[0]==decode(program)==expect,'Different implication')
    text = (ROOT/'Implications.lean').read_text()
    skeleton,lock = extract_locked_skeleton(text)
    check(digest(text.encode())==LAW and skeleton.count('PROOF_SLOT:')==5 and
          verify_repair_preserves_lock(skeleton,text)[0] and not verify_repair_preserves_lock(
          skeleton,text.replace('negative = 0','positive = 0'))[0],'Wrong statement')
    report = proof(ROOT/'Implications.lean',['Implications.'+j for j in (
        'veto','sumRank','reverse','extend','failedPair')])
    check(report['status']=='lean_kernel_verified' and report['sha256']==LAW,'Proof failed')
    return dict(lock=lock,report=report,table=expect,filter=test)


def main(mode):
    evidence = audit(12,TWELVE,ELEVEN,'trials.holo',FIT12,eleven)
    _,code = twelve()
    law = check_law(code)
    print('verified',code[-2:],law['report']['status'],flush=True)
    seal('retention12.holo',mode,dict(audit=evidence,law=law,program=ident(code)))


if __name__=='__main__':
    main(argv[1])
