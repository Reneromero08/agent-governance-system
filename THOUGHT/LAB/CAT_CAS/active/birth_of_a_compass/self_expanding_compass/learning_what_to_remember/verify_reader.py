"""Shared cold checks on the response-bank expansion beginning at reader 28.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inverse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate possible worlds by inverting learned sensor invariants
BRANCH_STATUS: OPEN
OFF_MOONSHOT: equivariant binary probes, fixed sensor, two inversions
"""
from evidence import ROOT,digest,ident,check,take,seal,source
from extend_writer import first_responses,locked,retained,projection,decode,digits,address
from horizon_writer import programs,recover,undo,response,banks
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock


def read(stage,pin,parent):
    packet = take('reader%d.holo'%stage,pin)
    check(packet['stage']==stage and packet['origin']==parent and
          packet['state']==ident(packet['weights']),'Wrong reader')
    net = recover(packet['weights'])
    return net,programs(net,stage)


def legacy(stage,load,pin,mode,files):
    net,reader = load()
    errors = first_responses(net)
    print('legacy',errors,flush=True)
    seal('first%d.holo'%stage,mode,dict(reader=pin,errors=errors,programs=ident(reader),
         inputs=source('verify_reader.py','package_history.py',*files)))


def theorem(name,pin,names,alter):
    path = ROOT/(name+'.lean')
    body = path.read_text()
    skeleton,guard = extract_locked_skeleton(body)
    check(digest(path.read_bytes())==pin and skeleton.count('PROOF_SLOT:')==len(names) and
          verify_repair_preserves_lock(skeleton,body)[0] and not
          verify_repair_preserves_lock(skeleton,body.replace(*alter))[0],'Changed law')
    required = [name+'.'+s for s in names]
    record = proof(path,required)
    check(record['status']=='lean_kernel_verified' and record['sha256']==pin and
          set(record['dependencies'])==set(required),'Proof mismatch')
    return record,guard


def audit(stage,pin,train,parent,prior):
    net,reader = read(stage,pin,parent)
    original,before = prior()
    packet = take('reader%d.holo'%stage,pin)
    study = take('discover%d.holo'%stage,train)
    event = study['event']
    stamp = event['write']
    check(study['reader']==pin and ident(event)==packet['trial'] and event['origin']==parent
          and source(*event['inputs'])==event['inputs'] and reader[:-1]==before
          and ident(before)==event['study']['model'] and reader[stage]==event['program'],
          'Different intervention')
    back = undo(net,packet['journal'])
    check(ident(packet['journal'])==stamp['journal'] and back.export()==original.export()
          and ident(back.export())==stamp['old'] and locked(original)==stamp['owner']==locked(net)
          and stamp['state']==packet['state'] and retained(projection(original),net)==stamp['retained'],
          'Failure to retain parent')
    views = banks(stage-1)
    drift = (response(original,views)-response(net,views)).abs().max().item()
    check(stamp['protected']==[64*len(views),drift.hex()] and drift<3.e-12,'Old response change')
    rejected = 0
    for i in address(stage,len(reader[stage])):
        row = digits(stage,reader[stage])
        row[i] ^= 1
        try:
            decode(stage,row)
        except ValueError:
            rejected += 1
    check(rejected==len(address(stage,len(reader[stage])))==12+4*len(reader[stage]),
          'Missed digit corruption')
    return reader,event,dict(rollback=stamp['old'],retained=stamp['retained'],
                             protected=stamp['protected'],rejected=rejected)
