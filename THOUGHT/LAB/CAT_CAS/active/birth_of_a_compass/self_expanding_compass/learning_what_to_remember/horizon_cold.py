"""Read the branch entirely from weights and audit the exact inherited state.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_horizon.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to change how the next probe is chosen
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from sys import argv
from evidence import ROOT,digest,ident,check,take,seal,source
from inquiry_cold import latest,WEIGHTS
from extend_writer import first_responses,torch,locked,retained,projection,decode,digits
from horizon_writer import programs,recover,undo,response,banks
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock

NEW = '1aa0c34fd9225e2a7086e740268c3337eb2d7010c3b3bb219356a6f793907eaf'
STUDY = '65b9de4d6c9d0770c80b6d07cd5ec6da37d953d5ea21a75d04c6bcae493eff6f'
LAW = '204479c17bb63ddf25c832710b25a579df6900e2dfa9c70a839b162770b1aa4f'


def current():
    data = take('reader24.holo',NEW)
    check(data['stage']==24 and data['origin']==WEIGHTS
          and data['state']==ident(data['weights']),'Broken weight envelope')
    net = recover(data['weights'])
    return net,programs(net,24)


def history(mode):
    net,reader = current()
    errors = first_responses(net)
    print('legacy',errors,flush=True)
    seal('first24.holo',mode,dict(reader=NEW,errors=errors,programs=ident(reader),
         inputs=source('horizon_history.py','package_history.py','horizon_cold.py')))


def theorem():
    path = ROOT/'HorizonRule.lean'
    body = path.read_text()
    skeleton,guard = extract_locked_skeleton(body)
    check(digest(path.read_bytes())==LAW and skeleton.count('PROOF_SLOT:')==4 and
          verify_repair_preserves_lock(skeleton,body)[0] and not
          verify_repair_preserves_lock(skeleton,body.replace('8*t','7*t'))[0],'Law lock')
    required = ['HorizonRule.'+n for n in ('threshold','gap','both','suffix')]
    record = proof(path,required)
    check(record['status']=='lean_kernel_verified' and record['sha256']==LAW and
          set(record['dependencies'])==set(required),'Failed kernel audit')
    return record,guard


def main(mode):
    net,reader = current()
    original,before = latest()
    data = take('reader24.holo',NEW)
    study = take('discover24.holo',STUDY)
    event = study['event']
    write = event['write']
    back = undo(net,data['journal'])
    check(ident(event)==data['trial'] and study['reader']==NEW and
          event['origin']==WEIGHTS and source(*event['inputs'])==event['inputs']
          and reader==before+[event['study']['selected']] and
          ident(before)==event['study']['model'] and
          reader[24]==[8,3,0,2,13,0,0,1,1,2,0,1,0],'Changed outcome')
    check(back.export()==original.export() and write['old']==ident(back.export()) and
          write['state']==data['state'] and ident(data['journal'])==write['journal']
          and locked(original)==write['owner']==locked(net) and
          retained(projection(original),net)==write['retained'],'Lost previous reader')
    drift = (response(original,banks(23))-response(net,banks(23))).abs().max().item()
    check(write['protected']==[64,drift.hex()] and drift<3.e-12,'Moved bank')
    altered = bytearray.fromhex(data['journal'])
    altered[0] ^= 1
    check(undo(net,altered.hex()).export()!=original.export(),'Corrupt rollback')
    tamper = recover(net.export())
    with torch.no_grad():
        tamper.head.weight[0,0] += 0.1
    check(locked(tamper)!=write['owner'],'Unauthorized edit')
    rejected = 0
    for j in range(64):
        row = digits(24,reader[-1])
        row[j] ^= 1
        try:
            decode(24,row)
        except ValueError:
            rejected += 1
    check(rejected==64,'Missed checksum corruption')
    law,guard = theorem()
    print('verified',rejected,law['dependencies'],flush=True)
    seal('rule24.holo',mode,dict(reader=NEW,study=STUDY,law=law,lock=guard,
         drift=write['protected'],retained=write['retained'],rejected=rejected,
         rollback=write['old'],inputs=source('horizon_cold.py','horizon_writer.py')))


if __name__=='__main__':
    main(argv[1])
