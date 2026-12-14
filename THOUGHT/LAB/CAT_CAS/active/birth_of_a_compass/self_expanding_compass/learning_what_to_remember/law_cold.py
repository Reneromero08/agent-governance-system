"""Cold-check the actual transition tables, their outputs and inherited computations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_law_growth.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, expand a sensor language from unexplained readings
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite commutative machines, known binary query and error interfaces
"""
from sys import argv
from evidence import ROOT,digest,ident,check,take,seal,source
from capacity_cold import MODEL,latest
from extend_writer import first_responses,locked,retained,projection,decode,digits,address
from horizon_writer import programs,recover,undo,response,banks
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock
from law_language import decode as machines,emit
from law_devices import load,bit,PIN

NET = '50e47a5ed9db815b17208fe8df0b5ad90a5dde5dd82001333cff20429b19378d'
TRAIN = 'fe53be2b9c823333241ba5d343e3b23c1553235d8944ef3bb890c14f710cf477'
LAW = '24eaf171548fe4b22e934f8b0d63130b5cb89831db7a195da3248ee9690471cb'


def current():
    packet = take('reader26.holo',NET)
    check(packet['stage']==26 and packet['origin']==MODEL and
          packet['state']==ident(packet['weights']),'Wrong reader')
    net = recover(packet['weights'])
    return net,programs(net,26)


def history(mode):
    net,reader = current()
    errors = first_responses(net)
    print('legacy',errors,flush=True)
    seal('first26.holo',mode,dict(reader=NET,errors=errors,programs=ident(reader),
         inputs=source('law_history.py','package_history.py','law_cold.py')))


def theorem():
    path = ROOT/'SensorGrowth.lean'
    body = path.read_text()
    skeleton,guard = extract_locked_skeleton(body)
    check(digest(path.read_bytes())==LAW and skeleton.count('PROOF_SLOT:')==4 and
          verify_repair_preserves_lock(skeleton,body)[0] and not
          verify_repair_preserves_lock(skeleton,body.replace('1-a','1+a'))[0],'Changed law')
    required = ['SensorGrowth.'+s for s in ('parity','cap','exactOne','third')]
    record = proof(path,required)
    check(record['status']=='lean_kernel_verified' and record['sha256']==LAW and
          set(record['dependencies'])==set(required),'Proof mismatch')
    return record,guard


def verify(program,study,logs):
    owner = load()
    bank = machines(program)
    check(bank==[((0,1,1,0),2),((0,1,1,2,2,2),2)],'Other machine declarations')
    # Test every occupancy split through 64 active names, including extremes.
    scans = 0
    for r in range(1,65):
        for h in range(r+1):
            s,q = (1<<r)-1,((1<<h)-1)|(1<<r)
            for i,m in enumerate(bank):
                check(emit(m,s,q)==bit(owner,i+2,s,q),'Extrapolation error')
                scans += 1
    cols = [[sum(bit(owner,d,s,q)<<(q-1) for q in range(1,63))
             for s in range(1,64)] for d in range(4)]
    count = 0
    for i,log in enumerate(logs):
        w = sum(z<<(q-1) for q,z in log)
        seen = [[d,s+1] for d,row in enumerate(cols)
                for s,b in enumerate(row) if (b^w).bit_count()<=2]
        check(seen==study['family'][i],'Incorrect calibration uncertainty')
        count += len(seen)
    check(len(study['cover'])==1 and len(study['cover'][0])==2,'Unresolved minimum')
    return dict(cases=scans,compatible=count,calibrations=len(logs))


def main(mode):
    net,reader = current()
    original,before = latest()
    packet = take('reader26.holo',NET)
    study = take('discover26.holo',TRAIN)
    event = study['event']
    stamp = event['write']
    check(study['reader']==NET and ident(event)==packet['trial'] and event['owner']==PIN
          and event['origin']==MODEL and source(*event['inputs'])==event['inputs']
          and reader[:-1]==before and ident(before)==event['study']['model'] and
          reader[26]==event['study']['program'],'Different intervention')
    back = undo(net,packet['journal'])
    check(ident(packet['journal'])==stamp['journal'] and back.export()==original.export()
          and ident(back.export())==stamp['old'] and locked(original)==stamp['owner']==locked(net)
          and stamp['state']==packet['state'] and retained(projection(original),net)==stamp['retained'],
          'Failure to retain parent')
    drift = (response(original,banks(25))-response(net,banks(25))).abs().max().item()
    check(stamp['protected']==[192,drift.hex()] and drift<3.e-12,'Old response change')
    rejected = 0
    for i in address(26,len(reader[26])):
        row = digits(26,reader[26])
        row[i] ^= 1
        try:
            decode(26,row)
        except ValueError:
            rejected += 1
    check(rejected==44,'Missed digit corruption')
    audit = verify(reader[26],event['study'],event['observations'])
    law,guard = theorem()
    print('cold',audit,law['status'],rejected,flush=True)
    seal('rule26.holo',mode,dict(reader=NET,study=TRAIN,proof=law,lock=guard,audit=audit,
         rollback=stamp['old'],retained=stamp['retained'],protected=stamp['protected'],
         rejected=rejected,inputs=source('law_cold.py','law_devices.py','law_language.py')))


if __name__=='__main__':
    main(argv[1])
