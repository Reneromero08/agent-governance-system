"""Check the reader's induced capacity test against a separately written derivation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_capacity.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize when a desired guarantee has become impossible
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from sys import argv
from evidence import ROOT,digest,ident,check,take,seal,source
from horizon_cold import NEW,current
from extend_writer import first_responses,locked,retained,projection,decode,digits,address
from horizon_writer import programs,recover,undo,response,banks
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock

MODEL = '1f83ec479726c47037e77c8786f953a874c56f515d782cf1259809efe9c2fbcf'
FIT = '25314b00f8176ffac229071bd6f800b238940622cab937b29549581da316f5b9'
LAW = 'eb92ee8ab9f783cf4ef3b2cc915be1d689626ff95a47db34c6dece488034ba73'


def latest():
    data = take('reader25.holo',MODEL)
    check(data['stage']==25 and data['origin']==NEW and
          data['state']==ident(data['weights']),'Invalid reader')
    net = recover(data['weights'])
    return net,programs(net,25)


def history(mode):
    net,reader = latest()
    errors = first_responses(net)
    print('legacy',errors,flush=True)
    seal('first25.holo',mode,dict(reader=MODEL,errors=errors,programs=ident(reader),
         inputs=source('capacity_history.py','package_history.py','capacity_cold.py')))


def theorem():
    path = ROOT/'CapacityRule.lean'
    body = path.read_text()
    skeleton,guard = extract_locked_skeleton(body)
    check(digest(path.read_bytes())==LAW and skeleton.count('PROOF_SLOT:')==6 and
          verify_repair_preserves_lock(skeleton,body)[0] and not
          verify_repair_preserves_lock(skeleton,body.replace('2^k','3^k'))[0],'Changed law')
    required = ['CapacityRule.'+s for s in
                ('more','representative','divide','leaf','capacity','excluded')]
    record = proof(path,required)
    check(record['status']=='lean_kernel_verified' and record['sha256']==LAW and
          set(record['dependencies'])==set(required),'Proof mismatch')
    return record,guard


def literal(seen,k):
    groups = {}
    for s,_,credit in seen:
        label = s if s.bit_count()<=2 else 0
        count = sum(i.bit_count()<=credit for i in range(1<<k))
        groups[label] = max(groups.get(label,0),count)
    return sum(groups.values())


def validation(reader,n):
    from check_tails import survivors
    from horizon_logic import development
    from capacity_grammar import certificate
    m,roots = development(reader,n)
    count = 0
    excluded = []
    for i,(log,state,_) in enumerate(roots):
        seen = survivors(n,log)
        for k in range(7):
            v = certificate(reader[25],m,state,k)
            check(v==literal(seen,k),'Incorrect compiled price')
            count += 1
            if k>=2 and v>1<<k:
                excluded.append([i,k,v])
    return count,ident(roots),excluded


def main(mode):
    net,reader = latest()
    original,before = current()
    packet = take('reader25.holo',MODEL)
    study = take('discover25.holo',FIT)
    event = study['event']
    write = event['write']
    check(study['reader']==MODEL and ident(event)==packet['trial'] and
          event['origin']==NEW and source(*event['inputs'])==event['inputs'] and
          reader[:-1]==before and ident(before)==event['study']['model'] and
          reader[25]==event['study']['program']==[0,2,0,0,1,3,13,0,0,6,2],
          'Unexpected certificate')
    back = undo(net,packet['journal'])
    check(ident(packet['journal'])==write['journal'] and back.export()==original.export()
          and ident(back.export())==write['old'] and locked(original)==write['owner']==locked(net)
          and write['state']==packet['state'] and retained(projection(original),net)==write['retained'],
          'Reversal failed')
    drift = (response(original,banks(24))-response(net,banks(24))).abs().max().item()
    check(write['protected']==[128,drift.hex()] and drift<3.e-12,'Earlier bank moved')
    prior = take('reader24.holo',NEW)
    old = undo(back,prior['journal'])
    from inquiry_cold import WEIGHTS
    check(old.export()==take('reader23.holo',WEIGHTS)['weights'],'Two-step rollback')
    rejected = 0
    for j in address(25,len(reader[25])):
        row = digits(25,reader[-1])
        row[j] ^= 1
        try:
            decode(25,row)
        except ValueError:
            rejected += 1
    check(rejected==56,'Unchecked corruption')
    record,guard = theorem()
    tests = [validation(reader,n) for n in (6,7)]
    check(tests[0][1]==event['study']['roots'] and tests[0][2]==event['study']['excluded'],
          'Development drift')
    print('validated',[(j,len(v)) for j,_,v in tests],record['status'],flush=True)
    seal('rule25.holo',mode,dict(reader=MODEL,study=FIT,proof=record,lock=guard,
         tests=tests,retained=write['retained'],protected=write['protected'],
         rollback=[write['old'],ident(old.export())],rejected=rejected,inputs=source(
             'capacity_cold.py','horizon_cold.py','capacity_grammar.py','check_tails.py')))


if __name__=='__main__':
    main(argv[1])
