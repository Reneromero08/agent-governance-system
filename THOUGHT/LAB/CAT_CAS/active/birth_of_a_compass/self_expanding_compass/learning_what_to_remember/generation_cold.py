"""Check the veto against literal completions, inherited measurements and locked proofs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_generation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to construct questions from a capacity invariant
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied partial assignment language, binary queries, two inversions
"""
from itertools import product
from sys import argv
from evidence import ROOT,digest,ident,check,take,seal,source
from law_cold import NET,current
from extend_writer import first_responses,locked,retained,projection,decode,digits,address
from horizon_writer import programs,recover,undo,response,banks
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock
from law_devices import load,bit,PIN
from capacity_cold import literal
from build_query import Bank,extend,loads,live,update

MODEL = 'cf66678f752ae0b8f2d4689c503e40781e4414aaf045cc46c8369a945270f681'
TRAIN = '91e8671d169a5f4b1411674504a8d2e5f709874fced52a1274fcdf18d469476e'
LAW = '8e71654ed04ff92e7918d6967fc6b7b619bee75138b12d296c9a350e8e597a89'


def latest():
    packet = take('reader27.holo',MODEL)
    check(packet['stage']==27 and packet['origin']==NET and
          packet['state']==ident(packet['weights']),'Wrong reader')
    net = recover(packet['weights'])
    return net,programs(net,27)


def history(mode):
    net,reader = latest()
    errors = first_responses(net)
    print('legacy',errors,flush=True)
    seal('first27.holo',mode,dict(reader=MODEL,errors=errors,programs=ident(reader),
         inputs=source('generation_history.py','package_history.py','generation_cold.py')))


def theorem():
    path = ROOT/'Generation.lean'
    body = path.read_text()
    skeleton,guard = extract_locked_skeleton(body)
    check(digest(path.read_bytes())==LAW and skeleton.count('PROOF_SLOT:')==5 and
          verify_repair_preserves_lock(skeleton,body)[0] and not
          verify_repair_preserves_lock(skeleton,body.replace('c.credit - 1','c.credit'))[0],
          'Changed law')
    required = ['Generation.'+s for s in ('cell','group','monotone','bound','reject')]
    record = proof(path,required)
    check(record['status']=='lean_kernel_verified' and record['sha256']==LAW and
          set(record['dependencies'])==set(required),'Proof mismatch')
    return record,guard


def verify(reader):
    owner = load()
    gate = reader[27][:4]
    check(gate==[2,3,1,1] and reader[25][5]==3,'Wrong proof obligations')
    rows = [(s,d,(s+d)%3) for s in range(1,64) for d in range(4)]
    m = Bank(reader,6,rows)
    seen = live(m.start)
    columns = [sum(bit(owner,d,s,q)<<j for j,(s,d,r) in enumerate(rows)) for q in range(64)]
    check(columns==[m.column(q) for q in range(64)],'Compiler disagreement')
    comparisons = denied = 0
    for codes in product(range(3),repeat=6):
        f = (0,0,0,0)
        free = 0
        for j,c in enumerate(codes):
            if c==2:
                free |= m.incidence[j]
            else:
                f = extend(f,m.incidence[j],c)
        a,b = m.votes(f,free)
        completions = [q for q in range(64) if all(c==2 or q>>j&1==c for j,c in enumerate(codes))]
        no,yes = seen,seen
        for q in completions:
            no &= ~columns[q]
            yes &= columns[q]
        check((no,yes)==(a,b),'Unknown or forced bit misclassified')
        for h in (0,2,5,7):
            cut,cost = loads(m,m.start,h+1,gate,(a,b))
            oracle = [literal(m.rows(update(m.start,v)),h) for v in (no,yes)]
            check(oracle==cost and cut==(max(oracle)>1<<h),'Wrong charge')
            for q in completions:
                full = [m.price(update(m.start,v),h) for v in (~columns[q],columns[q])]
                check(all(i<=j for i,j in zip(oracle,full,strict=True))
                      and (not cut or max(full)>1<<h),'False veto')
                comparisons += 1
                denied += int(cut)
    return dict(owner=PIN,assignments=3**6,worlds=len(rows),comparisons=comparisons,denied=denied)


def main(mode):
    net,reader = latest()
    original,before = current()
    packet = take('reader27.holo',MODEL)
    study = take('discover27.holo',TRAIN)
    event = study['event']
    stamp = event['write']
    check(study['reader']==MODEL and ident(event)==packet['trial'] and event['origin']==NET
          and source(*event['inputs'])==event['inputs'] and reader[:-1]==before
          and ident(before)==event['study']['model'] and reader[27]==event['program']
          and event['gate']['best']==[reader[27][:4]],'Different intervention')
    back = undo(net,packet['journal'])
    check(ident(packet['journal'])==stamp['journal'] and back.export()==original.export()
          and ident(back.export())==stamp['old'] and locked(original)==stamp['owner']==locked(net)
          and stamp['state']==packet['state'] and retained(projection(original),net)==stamp['retained'],
          'Failure to retain parent')
    drift = (response(original,banks(26))-response(net,banks(26))).abs().max().item()
    check(stamp['protected']==[256,drift.hex()] and drift<3.e-12,'Old response change')
    rejected = 0
    for i in address(27,len(reader[27])):
        row = digits(27,reader[27])
        row[i] ^= 1
        try:
            decode(27,row)
        except ValueError:
            rejected += 1
    check(rejected==48,'Missed digit corruption')
    audit = verify(reader)
    law,guard = theorem()
    print('cold',audit,law['status'],rejected,flush=True)
    seal('rule27.holo',mode,dict(reader=MODEL,study=TRAIN,proof=law,lock=guard,audit=audit,
         rollback=stamp['old'],retained=stamp['retained'],protected=stamp['protected'],
         rejected=rejected,inputs=source('generation_cold.py','law_devices.py','build_query.py')))


if __name__=='__main__':
    main(argv[1])
