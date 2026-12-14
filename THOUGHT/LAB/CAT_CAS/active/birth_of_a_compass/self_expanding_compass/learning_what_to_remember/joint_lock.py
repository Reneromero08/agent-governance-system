"""Tie the locked conditional theorems to the independently checked bit intervals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_codes.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, certify the joint cost of choosing a probe and recovering a vote
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 histories with shared tables and fixed-length one-way memory
"""
from sys import argv
from evidence import ROOT,digest,take,seal,check
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock

PIN = '783b7c121b3b47b7ddc5f6e3061bc19f139318127a42279f3862d664d58f373d'
STATEMENT = 'c6680d6f85022acf127d3de36a608d59d2f2b66efd6a964a0426a5a9cfd0b138'


def main(mode):
    evidence = take('joint_check.holo',PIN)
    for name,a,b,bits in [('all',1570,1993,11),('balanced',700,991,10)]:
        x = evidence['rows'][name]
        check((x['packing'],x['classes'],x['bits'])==(a,b,bits),'Changed bounds')
    path = ROOT/'Joint.lean'
    text = path.read_text()
    skeleton,lock = extract_locked_skeleton(text)
    check(digest(text.encode())==STATEMENT and skeleton.count('PROOF_SLOT:')==5 and
          verify_repair_preserves_lock(skeleton,text)[0] and not
          verify_repair_preserves_lock(skeleton,text.replace('1570','1000'))[0],
          'Numerical hypothesis changed')
    record = proof(path,['Joint.'+name for name in (
                   'separate','menu','padding','widthFull','widthHalf')])
    check(record['status']=='lean_kernel_verified' and record['sha256']==STATEMENT,'Proof failed')
    seal('joint_lean.holo',mode,dict(evidence=PIN,lock=lock,report=record))


if __name__=='__main__':
    main(argv[1])
