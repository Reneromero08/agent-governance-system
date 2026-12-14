"""Check the sensor program recovered from the fourteenth write.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_bundles.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use an old replacement rule to construct a higher-order sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrated switch banks and anonymous functional relations
"""
from sys import argv
from evidence import check,take,ident,ROOT,digest,seal
from bundle_machine import wiring
from guard_cold import thirteen,THIRTEEN
from reborn import recover,audit
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock

FOURTEEN = '6e63c1c15535b41b8df5b1d7546e8b6172cea5011ec403742446d1cd07187f4e'
FIT14 = '5f135ab6901d7850ba7a1e26c9e143baeca37838e799d4b2ae1167378d5b3d6d'
LAW = '9ce4fa276d00fdd7c18deb715d8ea49c2b5b5ed673e636d893a0a14211895ea6'


def fourteen():
    return recover(14,FOURTEEN,THIRTEEN)


def main(mode):
    evidence = audit(14,FOURTEEN,THIRTEEN,'regroup.holo',FIT14,thirteen)
    _,code = fourteen()
    wire = wiring(code[:-1])
    check(ident(wire)==ident(take('regroup.holo',FIT14)['event']['wire']) and
          wire==([7,8],(0,1)) and code[-1]==[5,8,0,1,1,0],'Different observer')
    src = ROOT/'Bundles.lean'
    text = src.read_text()
    skeleton,lock = extract_locked_skeleton(text)
    altered = text.replace('miss : '+chr(172)+' covers','miss : covers')
    check(digest(text.encode())==LAW and skeleton.count('PROOF_SLOT:')==3 and
          verify_repair_preserves_lock(skeleton,text)[0] and
          not verify_repair_preserves_lock(skeleton,altered)[0],'Proof boundary')
    report = proof(src,['Bundle.'+j for j in ('positive','negative','indistinguishable')])
    check(report['status']=='lean_kernel_verified' and report['sha256']==LAW,'Proof failed')
    print('recovered',code[-1],report['status'],flush=True)
    seal('retention14.holo',mode,dict(audit=evidence,program=ident(code),lock=lock,report=report))


if __name__=='__main__':
    main(argv[1])
