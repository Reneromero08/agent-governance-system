"""Recover the new experiment from the neural state. Verify its local transitions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_sensors.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change how to probe when the sensor model fails
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed noiseless anonymous devices with one binary answer per query
"""
from sys import argv
from evidence import ROOT,check,seal,take,digest,source,ident
from merge_cold import IDS,reopen
from reborn import compare,recover
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock
from sensor_program import transitions

TWENTY = 'b093b8e1245715405454929741257aea3b4c8a66786b601ac7e95bf4aaf7de9e'
FIT = '90d2a4a43c819a361c6583331527eef1853b62b3d2ca1bc24b04496f9574019a'
LAW = 'e2535d346cc893d4e143fea6e8c53e027ff667905ff9444fdc2563338e55acff'


def twenty():
    return recover(20,TWENTY,IDS[19])


def verify(code):
    check(code==[4,6,1,2,2,6,2,9,2,3],'Different hypothesis or masks')
    check(transitions(tuple(code))=={(0,0):(3,0),(1,1):(3,1),
                                    (1,0):(1,-1),(0,1):(2,-1)},'Wrong branch')
    path = ROOT/'ChangedSensor.lean'
    text = path.read_text()
    skeleton,lock = extract_locked_skeleton(text)
    check(digest(path.read_bytes())==LAW and skeleton.count('PROOF_SLOT:')==4
          and verify_repair_preserves_lock(skeleton,text)[0] and not
          verify_repair_preserves_lock(skeleton,text.replace('l || r','l && r'))[0],
          'Proof obligations changed')
    required = ['ChangedSensor.'+key for key in ('partition','witness','finalTest','sameTrace')]
    record = proof(path,required)
    check(record['status']=='lean_kernel_verified' and record['sha256']==LAW and
          record['dependencies']=={k:[] for k in required},'Proof failed')
    return dict(lock=lock,proof=record)


def historical(mode):
    trial = take('discover20.holo',FIT)
    event = trial['event']
    check(source(*event['inputs'])==event['inputs'],'Altered fit')
    net,reader = twenty()
    # Same requirements as reborn.audit. The writer hashed the typed
    # calibration tables before JSON encoded integer keys as strings.
    # Verify a lossless typed round trip before checking the trial hash.
    from evidence import pack
    import json
    original = pack(event)
    for row in event['tables']:
        check(set(row[2])=={str(q) for q in range(1,15)},'Address scope')
        row[2] = {int(i):v for i,v in row[2].items()}
    check(pack(json.loads(pack(event)))==original,'Non-reversible key conversion')
    stamp = take('reader20.holo',TWENTY)
    check(ident(event)==stamp['trial'] and reader[-1]==event['code'] and
          ident(reader[:-1])==event['previous'] and trial['pin']==TWENTY and
          trial['stage']==20 and trial['origin']==IDS[19],'Provenance failure')
    retention = compare(net,*reopen(19),20)
    write = trial['write']
    check(write['rollback']==write['ancestor']==retention['ancestor'] and
          write['installed']==ident(net.export()),'Retention failure')
    log = dict(reader=TWENTY,parent=IDS[19],fit=FIT,retention=retention,
               program=ident(reader),trial=stamp['trial'],json=digest(original))
    print(20,retention['preserved'],retention['max_error'],flush=True)
    seal('retention20.holo',mode,dict(receipt=log,reopened=ident(reader),
                                     inputs=source('sensor_cold.py','sensor_history.py','archived_reader.py')))


def main(mode):
    import live_memory
    live_memory.run('check')
    _,reader = twenty()
    law = verify(reader[-1])
    print(law['proof']['dependencies'],flush=True)
    seal('sensor_law.holo',mode,dict(law=law,reopened=ident(reader),
                                    inputs=source('sensor_cold.py','live_memory.py')))


if __name__=='__main__':
    main(argv[1])
