"""Test retention and lock the theorem corresponding to the acquired veto.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_decoder.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise the rule for accepting evidence from inherited preparations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite symbolic meters and reversible relays
"""
from sys import argv
from archive import load,emit,check,ident,digest,HERE
from relay_cold import NINTH,recover,proof,extract_locked_skeleton,verify_repair_preserves_lock
from slots_new import instructions,reopen
from recover_menu import compare
from acceptance import FIELDS

TENTH = '4fb335089bdf328639df10963e4864d24b4f94b9014a66f052783f85a510ff1e'
FIT10 = '125014b07def0c1a9cfa26b60a0321f6822dfbe54b665d89373765771fa3e426'
PIN = 'c3a8ab3dcafb8ae17f3e22778f460919ca11a954c2c9f96cbdea6525c265cb2c'


def reopen_decision():
    data = load('reader10.holo',TENTH)
    check(data['stage']==10 and data['origin']==NINTH and data['state']==ident(data['weights']),
          'Changed origin')
    net = reopen(data['weights'])
    return net,instructions(net,10)


def test(mode):
    net,code = reopen_decision()
    trace = compare(net,*recover(),10)
    record = load('decision.holo',FIT10)
    stamp = record['write']
    check(ident(record['event'])==load('reader10.holo',TENTH)['trial'] and record['reader']==TENTH
          and record['event']['code']==code[-1] and record['event']['earlier']==ident(code[:-1])
          and stamp['installed']==ident(net.export()) and
          stamp['ancestor']==trace['ancestor']==stamp['rollback'],'Bad tenth write')
    check([(FIELDS[j//2],j%2) for j in code[-1]]==[('wanted',1),('reported',0)],'Different veto')
    path = HERE/'Decision.lean'
    text = path.read_text()
    skeleton,lock = extract_locked_skeleton(text)
    check(digest(path.read_bytes())==PIN and skeleton.count('PROOF_SLOT:')==3,'Wrong proof')
    check(verify_repair_preserves_lock(skeleton,text)[0] and not verify_repair_preserves_lock(
          skeleton,text.replace('signal a = signal b','signal a != signal b'))[0],'Changed relation')
    result = proof(path,['Decision.'+s for s in ('necessary','sufficient','reuse')])
    check(result['sha256']==PIN and result['status']=='lean_kernel_verified','Kernel failure')
    print('retention',trace['preserved'],trace['max_error'],result['status'],flush=True)
    emit('decision_law.holo',mode,dict(proof=result,lock=lock,reader=TENTH,development=FIT10,
                                      retention=trace,rule=code[-1]))


if __name__=='__main__':
    test(argv[1])
