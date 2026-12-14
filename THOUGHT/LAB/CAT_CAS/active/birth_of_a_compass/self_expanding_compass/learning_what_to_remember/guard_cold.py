"""Check the recovered hypotheses against locked theorems and minimal faults.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_guards.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to validate a conditional deduction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic panels with paid sensor comparisons
"""
from sys import argv
from evidence import check,ident,seal,take,digest,ROOT
from guards import clauses,cases,verify,requests,passes,read
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock,twelve,TWELVE,FIT12
from reborn import audit,recover

THIRTEEN = 'd5f0961ef81d60f471f1fec71dcc1f370063906ca964c8963ba3afd0dd89e3d5'
FIT13 = '56ab88b0b8599ced54cb2a389e067c7273e66c6f109092c655dbd5d8ecb66732'
LAW = '71dbe42ba701a136ef55e53d25420a5d237e8a60cddc815a5fb3e85221620978'


def thirteen():
    return recover(13,THIRTEEN,TWELVE)


def consistency(code):
    prior,proposal = code[-2:]
    check(take('trials.holo',FIT12)['event']['code']==prior and
          take('requirements.holo',FIT13)['event']['code']==proposal,'Bad extraction')
    verify(prior,proposal[:-1])
    # Names a,b,c,d in Lean denote the two roles at the two actions i,j.
    reference = [('0001',1,['ab'],'firstYes'),('0010',1,['ba'],'secondYes'),
                 ('0100',0,['ab'],'firstNo'),('0110',0,['ab','dc'],'swapNo'),
                 ('0110',1,['ba','cd'],'swapYes'),('0111',0,['dc'],'secondNo')]
    records = []
    for (form,bit),byte,expect in zip(clauses(prior),proposal[:-1],reference,strict=True):
        conditions = sorted(''.join('abcd'[2*i+r] for r,i in pair)
                            for pair in requests(form,byte))
        check((''.join(map(str,form)),bit,conditions)==expect[:3],'Lemma mismatch')
        witnesses = []
        for p in read(byte):
            faults = [d for d in cases(form,bit)
                      if all(passes(d,q) for q in read(byte) if q!=p)]
            check(faults,'Redundant premise in this conjunction')
            witnesses.append((p,faults[0]))
        records.append(dict(lemma=expect[3],guard=conditions,omission=witnesses))
    text = (ROOT/'Guards.lean').read_text()
    skeleton,lock = extract_locked_skeleton(text)
    altered = text.replace('ba : fixes b a','ba : fixes a b')
    check(digest(text.encode())==LAW and skeleton.count('PROOF_SLOT:')==6 and
          verify_repair_preserves_lock(skeleton,text)[0] and
          not verify_repair_preserves_lock(skeleton,altered)[0],'Statement unlocked')
    report = proof(ROOT/'Guards.lean',['Guard.'+r['lemma'] for r in records])
    check(report['status']=='lean_kernel_verified' and report['sha256']==LAW,'Proof failed')
    return dict(lock=lock,report=report,certificates=records)


def main(mode):
    evidence = audit(13,THIRTEEN,TWELVE,'requirements.holo',FIT13,twelve)
    _,code = thirteen()
    law = consistency(code)
    print('verified',code[-1],law['report']['status'],flush=True)
    seal('retention13.holo',mode,dict(audit=evidence,law=law,program=ident(code)))


if __name__=='__main__':
    main(argv[1])
