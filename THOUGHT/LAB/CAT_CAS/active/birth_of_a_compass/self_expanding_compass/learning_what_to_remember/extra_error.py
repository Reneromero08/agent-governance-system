"""Cross-check the board's two-error guard on both sets of stored observations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
import sys
from random import Random
from evidence import ROOT,check,take,seal,source,ident,digest
from model_check import literal
from unlabeled_meter import bit
from sensor_program import mask

OWNER = '24dfad03e2bbb26cb62d4f524dd57b53111f3472578e877d644bc2d00e7d8613'
A = '639aa2ceac28bc62af974b211d2d54d0375c51769bc2a75b2dc7e9b86e00c8c4'
B = '66ec68e51f5f8d863612f603a612f8f700961daba1b3aafbb339594b49f580a9'


def unique(n,log,allowance):
    # Convert both laws into overlap. For a support, the negative
    # readings it violates form a union of per-name violations.
    # Enumerate those attainable unions, never all schedules.
    proposals = set()
    for d in (0,1):
        full = (1<<n)-1
        queries = [q if d else full^q for q,z in log]
        goal = mask(i for i,(_,z) in enumerate(log) if z==d)
        words = [mask(i for i,q in enumerate(queries) if q>>j&1) for j in range(n)]
        bad = [p&~goal for p in words]
        unions = {0}
        for u in bad:
            if 0<u.bit_count()<=allowance:
                unions |= {v|u for v in unions if (u|v).bit_count()<=allowance}
        for u in sorted(unions):
            keep = [i for i,t in enumerate(bad) if not t&~u]
            top = mask(keep)
            if not top:
                continue
            def consistent(omit=-1):
                value = 0
                for j in keep:
                    if j!=omit:
                        value |= words[j]
                return (value^goal).bit_count()<=allowance
            if consistent():
                proposals.add(top)
                if len(proposals)>1:
                    return None
                if len(keep)>1 and any(consistent(j) for j in keep):
                    return None
    return next(iter(proposals)) if proposals else None


def audit(module,n,log,d,truth,faults,raw,stats):
    check(all((bit(truth,q,d)^int(j in faults))==z for j,(q,z) in enumerate(log)),
          'Trace inconsistent with seed')
    out = unique(n,log,2)
    ok,other = module.solve_up_to_2err_both_devices(n,*zip(*log,strict=True))
    check(ok and out==other and out in (None,truth),'Two-error disagreement')
    if n<=11:
        complete = {s for _,s in literal(n,log,lambda x:len(x)<=2)}
        check(out==(next(iter(complete)) if len(complete)==1 else None),'Literal failure')
    row = stats[len(faults)]
    for i,v in enumerate((1,raw==truth,raw is not None and raw!=truth,
                          out==truth,out is None,len(log),n<=11)):
        row[i] += v
    return out


def main(mode):
    src = ROOT.parents[1]/'neon_compass_aids/knowability_bridge'
    f = src/'compass_reader22_two_error_outer_guard.py'
    check(digest(f.read_bytes())==OWNER,'External control drift')
    sys.path.insert(0,str(src))
    import compass_reader22_two_error_outer_guard as neon
    check(neon.__file__==str(f),'Wrong cross-check')
    prev = take('reliability_score.holo',A)
    new = take('score23.holo',B)
    rows = {}
    results = []
    for name in ('old','new'):
        table = rows[name] = [[0]*7 for _ in range(3)]
        if name=='old':
            for n,d,s,faults,log,_,answer,_,_ in prev['samples']+prev['panels']:
                results.append(audit(neon,n,log,d,s,faults,answer,table))
        else:
            for run in new['panels']:
                if run['arm']!='learned':
                    continue
                n = run['n']
                for seed,faults,index in run['traces']:
                    j = seed-4921035-300*n
                    check(0<=j<16,'Unrecognized held-out seed')
                    k = (1,2,2,3,1,2,2,4)[j%8]
                    s = mask(Random(seed).sample(range(n),k))
                    log,_,answer = run['history'][index]
                    results.append(audit(neon,n,log,j//8,s,faults,answer,table))
        print(name,table,flush=True)
    seal('extra_error.holo',mode,dict(previous=A,current=B,owner=OWNER,rows=rows,
         claims=results,inputs=source('extra_error.py','model_check.py','unlabeled_meter.py')))


if __name__=='__main__':
    main(sys.argv[1])
