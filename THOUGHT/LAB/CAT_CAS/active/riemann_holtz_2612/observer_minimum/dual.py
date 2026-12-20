"""Verify paired QEMU captures and score joint advance and response limits.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B dual.py --verify
"""
from statistics import median
import json
import sys
from dual_guest import HERE,LAB,PLAN,RESULT,RAW,PAIRS,SEEDS,SOURCES,SERVICE,sha
from deadline import LAWS,TYPES,NAMES as PREVIOUS,FIELDS,verify_cases,late_audit

NAMES=(*PREVIOUS,'fused','anchor')
AXES=('step','span','reply')
CAP={32:2500,64:4600}
SUMMARY=HERE/'dual_costs.json'


def parse(b):
    lists=[]
    for metric in TYPES:
        lines=b[metric]['serial'].splitlines()
        assert len(lines)==122 and lines[0]=='OK' and lines[-1]=='PASS'
        lists.append(iter(lines[1:-1]))
    for n in ((32,64) if b['seed']%2 else (64,32)):
        finish=7*(n.bit_length()-1)+1
        counts,requests=verify_cases(b['seed'],n)
        hits={x[:4] for x in requests}
        for i,law in enumerate(LAWS):
            c=counts[i]
            expected=[n,i,112,*c,0,0]
            assert all(list(map(int,next(it).split()))==expected for it in lists)
            arms={}
            for j,name in enumerate(NAMES):
                arm=arms[name]={}
                for metric,it in zip(TYPES,lists):
                    row=list(map(int,next(it).split()))
                    assert len(row)==41 and row[0]==j
                    if metric=='ordinary':
                        v=[(hi<<32)+lo for hi,lo in zip(row[1:17:2],row[2:17:2])]
                        assert min(v)>0
                        paid=sum(v[:7])
                        arm.update(zip(FIELDS,v))
                        arm.update(total=paid,task=paid-v[4]-v[6],returned=paid+v[7])
                    obs=arm[metric]=[]
                    for ctrl in (0,1):
                        p={}
                        num=c[3+ctrl*2]
                        for k,axis in enumerate(AXES):
                            off=17+ctrl*12+4*k
                            hi,lo,at,total=row[off:off+4]
                            value=(hi<<32)|lo
                            job,t=divmod(at,256)
                            assert 0<=job<112 and 0<=t<=finish and value>0
                            if axis=='reply' or (axis=='span' and t<finish):
                                assert (i,ctrl,job,t) in hits
                            assert total==[112*(finish+1),num+112,num][k]
                            p[axis]=[value,job,t]
                        assert p['span'][0]>=p['step'][0]
                        obs.append(p)
            yield f'23311-23316-{n}-{law}',dict(seed=b['seed'],counts=c,arms=arms)
    assert all(not list(it) for it in lists)


def high(arm,axis,metric='counted'):
    return max(obs[axis][0] for obs in arm[metric])


def score():
    raw=json.loads(RAW.read_text())
    assert raw['sources']=={f:sha(HERE/f) for f in SOURCES}
    assert [b['seed'] for b in raw['boots']]==list(SEEDS)
    groups={k:[] for k in json.loads(PLAN.read_text())['holdouts']}
    late_audit.octet,late_audit.upper=late_audit.prepare()
    ro=0
    for b in raw['boots']:
        assert max(b['paths'].values())<=224 and set(b['ledger'])==set(SERVICE)
        ro=max(ro,*(b[m]['ro'] for m in TYPES))
        for key,data in parse(b):
            groups[key].append(data)
        print('Both builds verified',b['seed'],flush=True)
    assert ro<=61568
    rows={}
    for key,records in groups.items():
        cap=CAP[int(key.split('-')[2])]
        ratios=[]
        costs=[]
        direct=[]
        valid=True
        for rec in records:
            a=rec['arms']
            eligible=[k for k in NAMES[:-1] if high(a[k],'reply')<=cap]
            valid &= bool(eligible) and high(a['anchor'],'reply')<=cap
            best=min(eligible or NAMES[:-1],key=lambda k:(high(a[k],'step'),a[k]['total']))
            direct.append(best)
            ratios.append(high(a['anchor'],'step')/high(a[best],'step'))
            costs.append(a['anchor']['total']/a[best]['total'])
        def entry(value,price):
            return dict(value=value,costs=dict(dirty_bits=0,readonly_bytes=ro,clean_bytes=256,relative_total=price))
        med=median(ratios)
        signal=sum(r['counts'][8] for r in records)/sum(r['counts'][7] for r in records)
        rows[key]=dict(baseline=entry(1,1),candidate=entry(med,median(costs)),valid=valid,
                       uncertainty=max(abs(x-med) for x in ratios),signal=signal,noise=0)
        print(key,valid,sorted(set(direct)),round(med,5),round(median(costs),5))
    return dict(plan_sha256=sha(PLAN),trials=['anchor'],rows=rows),groups


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['--record'],['--verify']):
        raise SystemExit('Use python3 -B dual.py --verify')
    def save(path,data):
        doc=json.dumps(data,indent=2)+'\n'
        if sys.argv[1]=='--record':
            with path.open('x') as out:
                out.write(doc)
        else:
            assert path.read_text()==doc
    evidence,groups=score()
    save(PAIRS,evidence)
    save(SUMMARY,groups)
    save(RESULT,dict(evidence=str(PAIRS.relative_to(LAB)),sha256=sha(PAIRS),
                     replay='python3 -B '+str((HERE/'dual.py').relative_to(LAB))+' --verify',
                     limits='Observed paired maxima. Single advances and cumulative intervals separate. Raw SHA256 '+sha(RAW)))
