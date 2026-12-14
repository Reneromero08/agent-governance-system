"""Exhibit the missing comparison and check the conditional proof boundaries.

FRAME: calibration
REPRO: python -B shared_port.py check
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer the joint memory test to an independent two-stage evaluation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 and D16 games with shared tables and one message
"""
import sys
from evidence import ROOT,check,digest,source,seal,take
from five_plan import validate,DIR
from five_policy import policy
from five_judge import TABLES
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock

LAW = 'c1d1873b67455216079b8edad2b9fb7a0e7c38fba6769db9bcd0003fe6e3247c'
SCORE = 'c3d947dcd3020723f49d50693afe6ff0ad7218e01351151ce17236d00f5eb188'


def witness(data,sv):
    frames,idx,v,read,hist,balanced,works = sv._b4_history_info()
    identity = idx[(1,2,3,4)]
    other = idx[(-1,2,3,4)]
    p,q = idx[(3,2,1,4)],idx[(1,3,2,4)]
    menu = [identity,q]
    check(p in balanced and works(p,q) and not works(p,identity),'Not a forced choice')
    law = {'B4':(v,read)}
    rows = []
    for f in range(384):
        left = all(x>0 for x in frames[read[f][p]])
        right = all(x>0 for x in frames[read[f][q]])
        check(left==(frames[f][0]*frames[f][2]>0) and
              right==(frames[f][1]*frames[f][2]>0) and (left==right)==v[f],
              'The two signs do not compose')
    prefix = ('b4_balanced_joint','B4')
    for joint in (False,True):
        send,choose,final = policy(data,law,joint)
        cases = []
        for f in (identity,other):
            r = read[f][p]
            msg = send(*prefix,p,r)
            j = choose(*prefix,msg,menu)
            check(j==1,'Wrong routing')
            last = read[f][q]
            bit = final(*prefix,msg,menu,j,last)
            check(last==q and bit==(v[f] if joint else 'IMPOSSIBLE'),'Wrong certificate')
            cases.append(dict(frame=frames[f],first=frames[r],message=msg,
                              last=frames[last],vote=v[f],decision=bit))
        check((cases[0]['message']!=cases[1]['message'])==joint,'Unexpected distinction')
        rows.append(cases)
    print(rows,flush=True)
    return dict(p=frames[p],q=frames[q],all_frames=len(frames),cases=rows)


def main(mode):
    validate()
    results = take('five_result.holo',SCORE)
    data = take('five_tables.holo',TABLES)
    d = data['d16']
    check(results['tables']==TABLES and len(d['lower'])==36 and len(d['upper'])==49
          and len(results['obstructions'])==630,'Wrong hypotheses')
    sys.path.insert(0,str(DIR))
    import suite_v5 as sv
    rows = witness(data,sv)
    path = ROOT/'SharedPort.lean'
    text = path.read_text()
    skeleton,lock = extract_locked_skeleton(text)
    check(digest(path.read_bytes())==LAW and skeleton.count('PROOF_SLOT:')==3 and
          verify_repair_preserves_lock(skeleton,text)[0] and not
          verify_repair_preserves_lock(skeleton,text.replace('36','32'))[0],'Statement drift')
    report = proof(path,['SharedPort.cancel','SharedPort.forget','SharedPort.six'])
    check(report['status']=='lean_kernel_verified' and report['sha256']==LAW,'Proof failed')
    seal('shared_port.holo',mode,dict(score=SCORE,witness=rows,lock=lock,
         proof=report,code=source('shared_port.py')))


if __name__=='__main__':
    main(sys.argv[1])
