"""Verify paired QEMU captures and score joint advance and response limits.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B joint.py --verify
"""
from statistics import median
import json
import sys
from joint_guest import HERE,LAB,PLAN,RESULT,RAW,PAIRS,SEEDS,SOURCES,SERVICE,sha
from deadline import LAWS,TYPES,FIELDS,verify_cases,late_audit

from dual import NAMES as LEGACY,high
from dual_guest import SERVICE as OLD_SERVICE
from joint_lanes import check

VECTOR=('fixed','rotate')
NAMES=(*LEGACY,*VECTOR)
AXES=('step','span','reply')
SUMMARY=HERE/'joint_costs.json'


def parse(b):
    streams={}
    for kind,names in [('scalar',LEGACY),('vector',VECTOR)]:
        guest=b[kind]
        assert guest['seed']==b['seed']
        for metric in TYPES:
            lines=guest[metric]['serial'].splitlines()
            assert len(lines)==(122 if kind=='scalar' else 17)
            assert lines[0]=='OK' and lines[-1]=='PASS'
            body=lines[1:-1]
            if kind=='scalar':
                first=60 if b['seed']%2 else 0
                body=body[first:first+60]
            streams[kind,metric]=iter(body)
    counts,requests=verify_cases(b['seed'],64)
    hits={x[:4] for x in requests}
    for law,label in enumerate(LAWS):
        c=counts[law]
        expected=[64,law,112,*c,0,0]
        assert all(list(map(int,next(it).split()))==expected for it in streams.values())
        arms={}
        for kind,names in [('scalar',LEGACY),('vector',VECTOR)]:
            for j,name in enumerate(names):
                arm=arms[name]={}
                for metric in TYPES:
                    row=list(map(int,next(streams[kind,metric]).split()))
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
                            assert 0<=job<112 and 0<=t<=43 and value>0
                            if axis=='reply' or (axis=='span' and t<43):
                                assert (law,ctrl,job,t) in hits
                            assert total==[112*44,num+112,num][k]
                            p[axis]=[value,job,t]
                        assert p['span'][0]>=p['step'][0]
                        obs.append(p)
        yield f'24541-24546-64-{label}',dict(seed=b['seed'],counts=c,arms=arms)
    assert all(not list(it) for it in streams.values())


def score():
    raw=json.loads(RAW.read_text())
    assert raw['sources']=={f:sha(HERE/f) for f in SOURCES}
    assert [b['seed'] for b in raw['boots']]==list(SEEDS)
    groups={k:[] for k in json.loads(PLAN.read_text())['holdouts']}
    check()
    late_audit.octet,late_audit.upper=late_audit.prepare()
    ro={}
    for b in raw['boots']:
        for kind,methods in [('vector',SERVICE),('scalar',OLD_SERVICE)]:
            z=b[kind]
            assert max(z['paths'].values())<=224 and set(z['ledger'])==set(methods)
            ro[kind]=max(ro.get(kind,0),*(z[m]['ro'] for m in TYPES))
        for key,data in parse(b):
            groups[key].append(data)
        print('All four builds verified',b['seed'],flush=True)
    assert max(ro.values())<=61568
    costs={}
    pressure={}
    for name in NAMES:
        def peak(axis):
            return max(high(rec['arms'][name],axis) for rs in groups.values() for rec in rs)
        span,reply=peak('span'),peak('reply')
        costs[name]=dict(interval=span,reply=reply,dirty_bits=0,clean_bytes=256,
                         readonly_bytes=ro['vector' if name in VECTOR else 'scalar'])
        pressure[name]=max(span/10000,reply/5000)
        print(name,span,reply)
    direct=[k for k in NAMES[:-1] if pressure[k]<=1]
    rows={}
    for key,records in groups.items():
        ratios=[]
        winners=[]
        for rec in records:
            a=rec['arms']
            best=min(direct,key=lambda k:a[k]['total']) if direct else min(NAMES[:-1],key=pressure.get)
            winners.append(best)
            ratios.append(a['rotate']['total']/a[best]['total'])
        med=median(ratios)
        signal=sum(r['counts'][8] for r in records)/sum(r['counts'][7] for r in records)
        base={k:max(costs[m][k] for m in winners) for k in costs[best]}
        rows[key]=dict(baseline=dict(value=1,costs=base),candidate=dict(value=med,costs=costs['rotate']),
                       valid=bool(direct) and pressure['rotate']<=1,
                       uncertainty=max(abs(x-med) for x in ratios),signal=signal,noise=0)
        print(key,sorted(set(winners)),round(med,5),round(rows[key]['uncertainty'],5))
    return dict(plan_sha256=sha(PLAN),trials=['rotate'],rows=rows),groups


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['--record'],['--verify']):
        raise SystemExit('Use python3 -B joint.py --verify')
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
                     replay='python3 -B '+str((HERE/'joint.py').relative_to(LAB))+' --verify',
                     limits='Cumulative advance and reply maxima at 64 sites. Feasibility separate from speed. Raw SHA256 '+sha(RAW)))
