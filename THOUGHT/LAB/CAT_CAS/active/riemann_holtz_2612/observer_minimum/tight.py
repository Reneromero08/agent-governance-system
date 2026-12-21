"""Replay the four schedules, score hard limits and average complementary orders.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B tight.py --verify
"""
import json
import sys
from statistics import median
from tight_guest import HERE,LAB,SEEDS,SOURCES,RAW,PLAN,PAIRS,RESULT,FAMILIES,SERVICE,sha
from deadline import LAWS,FIELDS,verify_cases,late_audit
from joint_lanes import check
from dual import high

NAMES=('loop-fixed','loop-rotate','compiled-fixed','compiled-rotate')
AXES=('step','span','reply')
SUMMARY=HERE/'tight_costs.json'


def parse(item):
    streams={}
    seed=item['seed']
    for family in FAMILIES:
        first,second=item[family]
        for b in (first,second):
            assert b['seed']==seed and set(b['ledger'])==set(SERVICE)
            assert max(b['paths'].values())<=224
        for order,run in enumerate((first['ordinary'],second['ordinary'],first['counted'])):
            lines=run['serial'].splitlines()
            assert lines[0]=='OK' and lines[-1]=='PASS' and len(lines)==17
            streams[family,order]=iter(lines[1:-1])
    counts,requests=verify_cases(seed,64)
    hits={x[:4] for x in requests}
    for law,label in enumerate(LAWS):
        c=counts[law]
        expected=[64,law,112,*c,0,0]
        assert all(list(map(int,next(it).split()))==expected for it in streams.values())
        arms={}
        for family in FAMILIES:
            for j,layout in enumerate(('fixed','rotate')):
                arm=arms[family+'-'+layout]=dict(runs=[],ordinary=[],counted=[])
                for order in range(3):
                    row=list(map(int,next(streams[family,order]).split()))
                    assert row[0]==j and len(row)==41
                    if order<2:
                        v=[(hi<<32)+lo for hi,lo in zip(row[1:17:2],row[2:17:2])]
                        assert min(v)>0
                        paid=sum(v[:7])
                        arm['runs'].append(dict(**dict(zip(FIELDS,v)),task=paid-v[4]-v[6],total=paid,returned=paid+v[7]))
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
                        arm['counted' if order==2 else 'ordinary'].append(p)
                a,b=arm['runs']
                arm.update({k:(a[k]+b[k])/2 for k in a})
        yield f'25751-25756-64-{label}',dict(seed=seed,counts=c,arms=arms)
    assert all(not list(it) for it in streams.values())


def score():
    raw=json.loads(RAW.read_text())
    assert raw['sources']=={f:sha(HERE/f) for f in SOURCES}
    assert [b['seed'] for b in raw['boots']]==list(SEEDS)
    groups={k:[] for k in json.loads(PLAN.read_text())['holdouts']}
    check()
    late_audit.octet,late_audit.upper=late_audit.prepare()
    for item in raw['boots']:
        for key,data in parse(item):
            groups[key].append(data)
        print('Six boots verified',item['seed'],flush=True)
    costs={}
    pressure={}
    for name in NAMES:
        family=name.split('-')[0]
        ro=max(b[key]['ro'] for item in raw['boots'] for b in item[family] for key in ('ordinary','counted') if key in b)
        def peak(axis):
            return max(high(rec['arms'][name],axis) for rs in groups.values() for rec in rs)
        span,reply=peak('span'),peak('reply')
        costs[name]=dict(interval=span,reply=reply,dirty_bits=0,clean_bytes=256,readonly_bytes=ro)
        pressure[name]=max(span/8500,reply/5000)
        print(name,span,reply,ro)
    rows={}
    for key,records in groups.items():
        ratios=[]
        winners=[[],[]]
        valid=True
        for rec in records:
            a=rec['arms']
            for idx in range(2):
                eligible=[k for k in NAMES[idx::2] if pressure[k]<=1]
                valid &= bool(eligible)
                winner=min(eligible,key=lambda k:a[k]['total']) if eligible else min(NAMES[idx::2],key=pressure.get)
                winners[idx].append(winner)
            ratios.append(a[winners[1][-1]]['total']/a[winners[0][-1]]['total'])
        med=median(ratios)
        signal=sum(r['counts'][8] for r in records)/sum(r['counts'][7] for r in records)
        def entry(i,value):
            return dict(value=value,costs={k:max(costs[n][k] for n in winners[i]) for k in costs[NAMES[0]]})
        rows[key]=dict(baseline=entry(0,1),candidate=entry(1,med),valid=valid,
                       uncertainty=max(abs(x-med) for x in ratios),signal=signal,noise=0)
        print(key,round(med,5),round(rows[key]['uncertainty'],5),winners[1])
    return dict(plan_sha256=sha(PLAN),trials=['compiled-rotate','loop-rotate'],rows=rows),groups


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['--record'],['--verify']):
        raise SystemExit('Use python3 -B tight.py --verify')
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
                     replay='python3 -B '+str((HERE/'tight.py').relative_to(LAB))+' --verify',
                     limits='8500 cumulative and 5000 reply guest instructions. Separate speed gate. Raw SHA256 '+sha(RAW)))
