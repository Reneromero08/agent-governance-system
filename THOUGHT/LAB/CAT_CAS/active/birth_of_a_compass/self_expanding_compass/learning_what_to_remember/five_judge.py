"""Test two isolated callbacks against the original second-stage owner.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_five.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer the joint memory test to an independent two-stage evaluation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 and D16 games with shared tables and one message
"""
import sys
from evidence import check,ident,source,take,seal
from five_plan import validate,DIR,PINS,PUBLIC
from five_policy import policy
from dihedral import verify

TABLES = 'f5ee02c426edc26406416c932646437a2ec72a9157d1c730d5fe07197c67ef6d'


def export_check(data,b4):
    # Check indexing after translating the existing B4 table to v5.
    frames,_,votes,read,hist,balanced,resolves = b4
    check(len(frames)==384 and len(balanced)==224,'Wrong B4')
    masks = [{q for q in range(384) if resolves(p,q)} for p in range(384)]
    rows = []
    for name,first in [('balanced',balanced),('all',range(384))]:
        book = data['b4'][name]
        enc = {(p,r):m for p,r,m in book['send']}
        check(len(enc)==len(book['send']) and set(enc)=={(p,r) for p in first for r in hist[p]},
              'Incomplete export')
        by_code = [set() for _ in book['static']]
        for (p,r),m in enc.items():
            check(masks[p]==set(book['static'][m][0]),'Wrong menu')
            by_code[m].update(hist[p][r])
        verified = 0
        for union,(allowed,members) in zip(by_code,book['static'],strict=True):
            check(union and union==set(members),'Wrong possible frames')
            for q in allowed:
                outcomes = {}
                for f in union:
                    check(outcomes.setdefault(read[f][q],votes[f])==votes[f],'Contradictory reply')
                verified += len(outcomes)
        check(verified==book['receipt']['entries'],'Different enumeration')
        rows.append([name,len(enc),len(by_code),verified])
    return rows


def main(mode):
    validate()
    data = take('five_tables.holo',TABLES)
    check(data['pins']==PINS and data['public']==PUBLIC,'Unbound suite')
    sys.path.insert(0,str(DIR))
    import suite_v5 as sv
    import verify_suite_v5 as judge
    check(judge.sv5 is sv,'Module collision')
    b4 = sv._b4_history_info()
    d = sv._d16_history_info()
    groups = {'B4':b4[2:4],'D16':d[2:4]}
    counts = export_check(data,b4)
    conflicts = verify(data['d16'],sv)
    print('verified',counts,len(conflicts),flush=True)
    arms = {name:policy(data,groups,joint) for name,joint in
            [('route',False),('joint',True)]}
    # The owner builds records only after the callbacks are complete.
    records = sv._generate_full_records()
    public = [{k:v for k,v in row.items() if k!='secret'} for row in records]
    check(len(records)==40 and ident(public)==PUBLIC,'Different cases')
    results = {}
    for name,callbacks in arms.items():
        score = judge.evaluate_two_stage_policy(name,*callbacks,records)
        backward = judge.evaluate_two_stage_policy(name,*callbacks,list(reversed(records)))
        check(score==backward and score['tape_mutated']==score['tape_restored']=='40/40',
              'Order or tape dependence')
        print(name,score,flush=True)
        results[name] = score
    seal('five_result.holo',mode,dict(tables=TABLES,export=counts,obstructions=conflicts,
         results=results,public=PUBLIC,owner=PINS,sources=source('five_judge.py','run_five.py')))


if __name__=='__main__':
    main(sys.argv[1])
