"""Inspect the actual penultimate ambiguity and certify the extra-error lower bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from sys import argv
from evidence import ROOT,check,digest,ident,take,seal,source
from model_check import literal
from extra_error import B,unique
from reliable_cold import current
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock

NEW = 'a3e2869443ec9c4aa353a3fe3a28d2a6f90f2456b93d177a2f6596df3cfcb5f6'
LAW = '3891d37198a6019b16f4b4beb9105b980d9bc45de54b23edada1689948efed84'


def main(mode):
    data = take('score23.holo',B)
    test = take('extra_error.holo',NEW)
    check(test['current']==B and not any(test['claims'][720:]),'Guard reported a claim')
    results = []
    for name in ('exhaustive','panels'):
        for run in data[name]:
            if run['arm']!='learned':
                continue
            n = run['n']
            witnesses = []
            for log,_,_ in run['history']:
                worlds = literal(n,log[:-1],lambda t:len(t)<=1)
                replies = {}
                for d,a in sorted(worlds):
                    replies.setdefault(a,d)
                check(len(replies)>=2 and unique(n,log,2) is None,'Premise or conclusion failed')
                witnesses.append(sorted(replies.items())[:2])
            results.append((name,n,witnesses))
            print(name,n,len(witnesses),flush=True)
    p = ROOT/'LastReading.lean'
    text = p.read_text()
    skeleton,lock = extract_locked_skeleton(text)
    check(digest(p.read_bytes())==LAW and skeleton.count('PROOF_SLOT:')==3
          and verify_repair_preserves_lock(skeleton,text)[0] and not
          verify_repair_preserves_lock(skeleton,text.replace('extra < steps','steps < extra'))[0],
          'Statement changed')
    need = ['LastReading.'+x for x in ('persist','necessary','last')]
    record = proof(p,need)
    check(record['status']=='lean_kernel_verified' and record['sha256']==LAW and
          record['dependencies']=={k:[] for k in need},'Kernel or assumptions')
    seal('last23.holo',mode,dict(guard=NEW,score=B,checks=results,proof=record,lock=lock,
         inputs=source('LastReading.lean','last_reading.py','extra_error.py','model_check.py')))


if __name__=='__main__':
    main(argv[1])
