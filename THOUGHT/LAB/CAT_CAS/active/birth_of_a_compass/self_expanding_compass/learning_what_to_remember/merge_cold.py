"""Reopen each update. Check every comparison class and the general finite decision rule.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to preserve an observation for a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded public calibration histories with a one-way memory channel
"""
from sys import argv
from itertools import product
from evidence import ROOT,seal,check,take,digest,ident,source
from merge_language import permit
from spare_cold import SIXTEEN
from reborn import audit,recover
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock

IDS = {
    15:'d9db8f7b2617b9c7f6bece797ef2e0335e98f22c849f825c46c61b06b1c2ef9c',
    16:'d46fe8376463aa8fc9647f2647f75b9d0d1f9a0134ef42f1570b7d009822c2ce',
    17:'b9f9c02b1d9e73932179d02ea82581de8e996fed1db917372883110713f0492f',
    18:'e222ca3923e9f5f6fdefe2fdfadc3ec9bb324174998e9e6569ee43fe102953d5',
    19:'6eaceeef7fdb0f99f783d96168ece5958864b9657cbbb66c1b56549ed4298d53',
}
FIT = {
    17:'8a78dfd542932e76b78b9297c269189b7ddc2ef9f652307910c4f7a2d2fb661e',
    18:'9ac9ec21d4d615ace7f3878247facba73acbbaf9a75c55c74b9ac4362d6610eb',
    19:'32e858dd1e98248487b9ab445228ec988aace76245aedd396ce920830e0acb3b',
}
LAW = 'bbc15ac69e871f09fe883fb628adcd74b8750dd0d019c75aba680b5f9a8b54db'


def reopen(stage):
    check(IDS[16]==SIXTEEN,'Bad origin')
    return recover(stage,IDS[stage],IDS[stage-1])


def complete(code,level):
    # Unequal, both zero, both one, or equal other. These are all
    # comparisons available to the interpreter even on larger alphabets.
    general = [(0,1),(0,0),(1,1),(2,2)]
    fixed = [(0,0)]
    columns = [general,general[:3],general,general,
               general if level>=1 else fixed,general if level>=2 else fixed,general]
    count = conflicts = 0
    for pair in product(*columns):
        left,right = zip(*pair,strict=True)
        a,u,x,y,t,c,_ = left
        b,v,w,z,s,d,_ = right
        ok = a!=b or c!=d or (u==v and (not u or x!=w or t!=s or y==z))
        check(permit(code,[left],[right])==ok,'Incorrect generalization')
        count += 1
        conflicts += int(not ok)
    return [count,conflicts]


def verify_law():
    path = ROOT/'FutureMerge.lean'
    text = path.read_text()
    skeleton,lock = extract_locked_skeleton(text)
    check(digest(path.read_bytes())==LAW and skeleton.count('PROOF_SLOT:')==2
          and verify_repair_preserves_lock(skeleton,text)[0] and not
          verify_repair_preserves_lock(skeleton,text.replace('e.read = f.read','True'))[0],
          'A hypothesis changed')
    report = proof(path,['FutureMerge.necessary','FutureMerge.sufficient'])
    check(report['status']=='lean_kernel_verified' and report['sha256']==LAW,'Proof failed')
    return dict(lock=lock,proof=report)


def main(mode):
    records = []
    for stage in (17,18,19):
        name = 'merge'+str(stage)+'.holo'
        receipt = audit(stage,IDS[stage],IDS[stage-1],name,FIT[stage],lambda:reopen(stage-1))
        _,code = reopen(stage)
        behavior = complete(code[-1],stage-17)
        event = take(name,FIT[stage])['event']
        check(source(*event['inputs'])==event['inputs'],'Changed source')
        check(code[-1][8:]==code[17][8:],'Replaced training strategy')
        print(stage,behavior,code[-1],flush=True)
        records.append(dict(receipt=receipt,comparison=behavior,weights=ident(code)))
    law = verify_law()
    seal('merge_retention.holo',mode,dict(stages=records,law=law,code=source('merge_cold.py')))


if __name__=='__main__':
    main(argv[1])
