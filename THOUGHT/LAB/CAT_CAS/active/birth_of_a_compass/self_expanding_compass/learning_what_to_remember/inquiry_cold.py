"""Proof and weight binding for the first program derived under the new discrepancy model.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from sys import argv
from evidence import check,seal,take,digest,ROOT,source,ident
from reliable_cold import current,NEW
from extend_writer import (locked,projection,retained,readout,recover,torch,
                           first_responses,rights,decode,address,digits,widen)
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock

WEIGHTS = '30ac7c10eb8b7ec21e8a77c699fabd66d043175dfc236783256a3bcf2201a231'
STUDY = '28770c7b19c5930615c342242142e32d9c5e093dbc72fa17e6e979711c5dda8f'
LAW = '727509a91445d25c21264178f930007b5501761632e9aeadcd1f7f987ad6999d'


def latest():
    data = take('reader23.holo',WEIGHTS)
    check(data['stage']==23 and data['origin']==NEW and
          data['state']==ident(data['weights']),'Invalid weight packet')
    net = recover(data['weights'])
    return net,readout(net)


def history(mode):
    net,code = latest()
    errors = first_responses(net)
    print('legacy',errors,flush=True)
    seal('first23.holo',mode,dict(reader=WEIGHTS,errors=errors,programs=ident(code),
         inputs=source('inquiry_history.py','package_history.py','inquiry_cold.py')))


def main(mode):
    old,previous = current()
    net,reader = latest()
    rollback = projection(net)
    packet = take('reader23.holo',WEIGHTS)
    study = take('discover23.holo',STUDY)
    event = study['event']
    audit = event['write']
    check(study['reader']==WEIGHTS and ident(event)==packet['trial'] and
          event['origin']==NEW and source(*event['inputs'])==event['inputs'] and
          reader==previous+[event['study']['selected']] and
          ident(previous)==event['study']['model'],'Evidence mismatch')
    check(old.export()==rollback.export() and packet['state']==audit['state'] and
          ident(rollback.export())==audit['previous']==audit['rollback'] and
          locked(net)==audit['owner']==locked(widen(rollback)) and
          int(rights(net).sum())==896 and retained(old,net)==audit['retained'],
          'Rollback or restricted response drift')
    # An altered old coefficient cannot become part of an accepted rollback.
    damaged = recover(net.export())
    with torch.no_grad():
        damaged.head.weight[0,0] += 0.001
    check(ident(projection(damaged).export())!=audit['rollback'],'Broken rollback guard')
    # An update to the frozen lower-left block must also be detectable.
    damaged = recover(net.export())
    with torch.no_grad():
        damaged.core.layers[0]['attn'].qr.weight[24,0] += 0.001
    check(locked(damaged)!=audit['owner'],'Leakage not detected')
    rejected = 0
    for i in address(23,len(reader[-1])):
        row = digits(23,reader[-1])
        row[i] ^= 1
        try:
            decode(23,row)
        except ValueError:
            rejected += 1
    check(rejected==36 and reader[-1]==[2,13,0,5,9,5] and reader[22]==[1,2,2,0],
          'Different coefficients, law or checksum')
    path = ROOT/'FutureQuestions.lean'
    body = path.read_text()
    skeleton,guard = extract_locked_skeleton(body)
    check(digest(path.read_bytes())==LAW and skeleton.count('PROOF_SLOT:')==4 and
          verify_repair_preserves_lock(skeleton,body)[0] and not
          verify_repair_preserves_lock(skeleton,body.replace('13*','12*'))[0],'Law lock')
    required = ['FutureQuestions.'+n for n in ('accounting','comparison','partition','conservation')]
    record = proof(path,required)
    check(record['status']=='lean_kernel_verified' and record['sha256']==LAW and
          set(record['dependencies'])==set(required),'Failed kernel audit')
    print('cold',audit['retained'],rejected,record['dependencies'],flush=True)
    seal('rule23.holo',mode,dict(reader=WEIGHTS,study=STUDY,retained=audit['retained'],
         rollback=audit['rollback'],rejected=rejected,law=record,lock=guard,
         inputs=source('inquiry_cold.py','extend_writer.py')))


if __name__=='__main__':
    main(argv[1])
