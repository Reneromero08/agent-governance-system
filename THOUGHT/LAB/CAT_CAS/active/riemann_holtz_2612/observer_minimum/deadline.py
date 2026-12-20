"""Reconstruct every clock, check both guests and score hard budgets.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B deadline.py --verify
"""
import sys
import json
from statistics import median
from deadline_guest import HERE,LAB,PLAN,RESULT,RAW,PAIRS,SEEDS,sha,SOURCES
from surprise import LAWS as BASE,NAMES as PREVIOUS,oracle,FIELDS
from surprise_audit import expected
from evolve_audit import trajectory,ask
from bend_audit import generator,words
import late_audit

LAWS=(*BASE,'stress')
NAMES=(*PREVIOUS,'lag2','bytes')
TYPES=('ordinary','counted')
LIMITS=[512<<i for i in range(15)]
SUMMARY=HERE/'deadline_costs.json'


def inputs(seed,n):
    rng=generator(seed+n*907)
    patterns=words(n)
    for job in range(112):
        if job%2:
            x=patterns[next(rng)%(2*n)]
            delta=0
            while delta.bit_count()<n//8:
                delta|=1<<(next(rng)%n)
            x^=delta
        else:
            x=sum(next(rng)<<(32*i) for i in range(n//32))
        yield x


def requests(seed,n,job):
    last=7*(n.bit_length()-1)
    start=0xc4b12a6d^(seed*7291+n*5101+job*0x2571c)
    key=0x72c9ad67^(seed*21179+n*1087+job*0xadd3b)
    cut=1+(key^start)%(last-1)
    clock=generator(start)
    on=False
    for t in range(last+1):
        on^=next(clock)%8==0
        u=next(clock)
        hits=[u%16==0,u%4!=0,u%8!=0 if on else u%32==0,
              u%64==0 if t%(last//7) else u%4!=0,t>=last-1]
        for ctrl in range(2):
            change=bool(ctrl and t>cut)
            rand=generator(((key+t*2654435769)&0xffffffff)^(0x34dcba17 if change else 0))
            kind,k=next(rand)%3,next(rand)%(2*n)
            masks=[next(rand)%(1<<(n//4)) for _ in range(8)]
            if not any(masks):
                masks[0]=1
            for law,hit in enumerate(hits):
                if hit!=change:
                    if law==4 and not change:
                        yield law,ctrl,t,1+((t+job)%2),0,[(1<<(n//4))-1]*8
                    else:
                        yield law,ctrl,t,kind,k,masks


def verify_cases(seed,n):
    records=oracle(seed,n)
    assert records==[a for a,_,_ in expected(seed,n)]
    stress=[0,0,0,0,2166136261,0,2166136261,0,0,0]
    def update(slot,values):
        for v in values:
            stress[slot]=((stress[slot]^v)*16777619)&0xffffffff
    valid=set()
    for job,x in enumerate(inputs(seed,n)):
        for slot in (4,6):
            update(slot,[x&0xffffffff,x>>32])
        field=list(trajectory(x,n))
        for law,ctrl,t,kind,k,masks in requests(seed,n,job):
            valid.add((law,ctrl,job,t,kind))
            if law!=4:
                continue
            tags=[16*(j//2)+2*i+j%2 for i,m in enumerate(masks) for j in range(n//4) if m>>j&1]
            ans=ask(field[t],kind,k,tags)
            assert ans<2**64
            update(4+2*ctrl,[t,kind,k,0]+[a+65536*b for a,b in zip(masks[::2],masks[1::2])]+[ans&0xffffffff,ans>>32])
            stress[3+2*ctrl]+=1
            if not ctrl:
                stress[kind]+=1
                stress[7]+=1
                stress[8]+=ans!=ask(field[t-1],kind,k,tags)
    return records+[stress],valid


def parse(boot,n,streams):
    counts,valid=verify_cases(boot['seed'],n)
    for law,label in enumerate(LAWS):
        c=counts[law]
        head=[n,law,112,*c,0,0]
        assert all(list(map(int,next(it).split()))==head for it in streams)
        data={}
        for i,name in enumerate(NAMES):
            arm=data[name]={}
            for metric,it in zip(TYPES,streams):
                r=list(map(int,next(it).split()))
                assert len(r)==59 and r[0]==i
                if metric=='ordinary':
                    v=[hi*2**32+lo for hi,lo in zip(r[1:17:2],r[2:17:2])]
                    assert min(v)>0
                    paid=sum(v[:7])
                    arm.update(zip(FIELDS,v))
                    arm.update(total=paid,returned=paid+v[7],task=paid-v[4]-v[6])
                arm[metric]=[]
                for ctrl,offset in enumerate((17,38)):
                    hi,lo,job,t,kind,hits,*miss=r[offset:offset+21]
                    peak=hi*2**32+lo
                    assert (law,ctrl,job,t,kind) in valid and hits==c[3+2*ctrl]
                    assert sorted(miss,reverse=True)==miss and 0<=min(miss)<=max(miss)<=hits
                    assert peak>0 and all((peak>q)==(v>0) for q,v in zip(LIMITS,miss))
                    arm[metric].append(dict(peak=peak,job=job,t=t,kind=kind,miss=miss))
        yield f'22131-22136-{n}-{label}',dict(seed=boot['seed'],counts=c,arms=data)


def worst(arm,metric):
    return max(z['peak'] for z in arm[metric])


def score():
    raw=json.loads(RAW.read_text())
    assert raw['sources']=={f:sha(HERE/f) for f in SOURCES}
    assert [b['seed'] for b in raw['boots']]==list(SEEDS)
    late_audit.octet,late_audit.upper=late_audit.prepare()
    groups={k:[] for k in json.loads(PLAN.read_text())['holdouts']}
    ro=0
    for b in raw['boots']:
        assert max(b['paths'].values())<=224
        streams=[]
        for metric in TYPES:
            ro=max(ro,b[metric]['ro'])
            lines=b[metric]['serial'].splitlines()
            assert lines[0]=='OK' and lines[-1]=='PASS' and len(lines)==102
            streams.append(iter(lines[1:-1]))
        for n in (32,64):
            for key,record in parse(b,n,streams):
                groups[key].append(record)
        assert all(not list(it) for it in streams)
        print('Both builds and independent questions verified',b['seed'],flush=True)
    assert ro<=61568
    rows={}
    for key,records in groups.items():
        ratios=[]
        costs=[]
        for rec in records:
            a=rec['arms']
            best=min(NAMES[:-1],key=lambda k:(worst(a[k],'counted'),a[k]['total']))
            ratios.append(worst(a['bytes'],'counted')/worst(a[best],'counted'))
            costs.append(a['bytes']['total']/a[best]['total'])
        def entry(value,price):
            return dict(value=value,costs=dict(dirty_bits=0,readonly_bytes=ro,clean_bytes=256,relative_total=price))
        med=median(ratios)
        stale=sum(r['counts'][8] for r in records)
        eligible=sum(r['counts'][7] for r in records)
        rows[key]=dict(baseline=entry(1,1),candidate=entry(med,median(costs)),
                       uncertainty=max(abs(x-med) for x in ratios),valid=True,signal=stale/eligible,noise=0)
        print(key,round(med,4),round(median(costs),4))
    return dict(plan_sha256=sha(PLAN),trials=['bytes'],rows=rows),groups


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['--record'],['--verify']):
        raise SystemExit('Use python3 -B deadline.py --verify')
    def save(path,data):
        doc=json.dumps(data,indent=2)+'\n'
        if sys.argv[1]=='--record':
            with path.open('x') as out:
                out.write(doc)
        else:
            assert path.read_text()==doc
    pairs,groups=score()
    save(PAIRS,pairs)
    save(SUMMARY,groups)
    save(RESULT,dict(evidence=str(PAIRS.relative_to(LAB)),sha256=sha(PAIRS),
                     replay='python3 -B '+str((HERE/'deadline.py').relative_to(LAB))+' --verify',
                     limits='Observed zero misses only. Elapsed time and instruction budgets separate. Raw SHA256 '+sha(RAW)))
