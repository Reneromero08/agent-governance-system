"""Reopen the intervention and compare it to the condition for a valid halt.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reopen.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find and repair unsupported termination in an inherited search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded membership measurements on passive synthetic switch panels
"""
from sys import argv
from evidence import ROOT,check,digest,ident,seal
from bundle_cold import fourteen,FOURTEEN
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock
from reborn import recover,audit

FIFTEEN = 'd9db8f7b2617b9c7f6bece797ef2e0335e98f22c849f825c46c61b06b1c2ef9c'
FIT15 = '1863dd92826f46cea507824dd550f475bd00f862705c4979a1b813e8d6dd3b1c'
LAW = '51f7385437b74f08519e6620b84c986ce605dd48499489b2cb1bf10f6e6e32d7'


def fifteen():
    return recover(15,FIFTEEN,FOURTEEN)


def main(mode):
    evidence = audit(15,FIFTEEN,FOURTEEN,'omission.holo',FIT15,fourteen)
    _,code = fifteen()
    check(code[-2][2:5]==[0,1,1],'Wrong overlap assumption')
    rule,signal,method = code[-1]
    check((signal,method)==(0,2) and all((rule>>x&1)==int(x&3==0) for x in range(8)),
          'Mismatch with theorem')
    path = ROOT/'Closure.lean'
    src = path.read_text()
    skeleton,lock = extract_locked_skeleton(src)
    changed = src.replace('miss : '+chr(172)+' hit','miss : hit')
    check(digest(src.encode())==LAW and skeleton.count('PROOF_SLOT:')==3 and
          verify_repair_preserves_lock(skeleton,src)[0] and
          not verify_repair_preserves_lock(skeleton,changed)[0],'Statement changed')
    report = proof(path,['Closure.'+j for j in ('accept','reopen','scan')])
    check(report['status']=='lean_kernel_verified' and report['sha256']==LAW,'Proof error')
    print(code[-1],report['status'],flush=True)
    seal('retention15.holo',mode,dict(audit=evidence,program=ident(code),lock=lock,report=report))


if __name__=='__main__':
    main(argv[1])
