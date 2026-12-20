"""Replay exact trajectories and cost the two matched schedules.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B evolve.py --verify
"""
from statistics import median
import json
import sys
from evolve_guest import (HERE,LAB,PLAN,RAW,PAIRS,RESULT,SUMMARY,SEEDS,NAMES,bounds,sha)
from late import stream,evaluate
from defer import stage
from defer_constants import generate


def motion(p,s):
    q=list(p)
    for offset in range(0,len(p),2*s):
        for i in range(offset,offset+s):
            a,b=p[i]
            c,d=p[i+s]
            q[i]=min(a+c,b+d+2),min(b+d,a+c+2)
            q[i+s]=min(a+d,b+c+2),min(b+c,a+d+2)
    return q


def oracle(seed,n,step,f):
    data=stream(seed+401*n+2851*f)
    h=2166136261
    counts=[0,0,0]
    changed=masked=other=0
    lg=n.bit_length()-1
    for job in range(120):
        if f:
            tag=next(data)%(2*n)
            x=sum((((tag//2&j).bit_count()+tag)%2)<<j for j in range(n))
            flips=set()
            while len(flips)<n//8:
                flips.add(next(data)%n)
            x^=sum(1<<i for i in flips)
        else:
            x=next(data)+((next(data)<<32) if n==64 else 0)
        q=stage(stage([((x>>j)&1,1-((x>>j)&1)) for j in range(n)]))
        start=0x31872bab^(seed*9239+n*463+f*2579+job*0x78fba1)
        values=[x]
        for t in range(7*lg+1):
            if t:
                q=motion(q,1<<((t-1)%lg))
            if t%step:
                continue
            costs=[v for row in q for v in row]
            key=(start+0x9e3779b9*t)%2**32
            assert key
            source=stream(key)
            kind=next(source)%3
            counts[kind]+=1
            point=next(source)%(2*n)
            masks=[next(source)%(1<<(n//4)) for j in range(8)]
            if not any(masks):
                masks[0]=1
            answer=evaluate(costs,kind,(point,masks))
            assert 0<=answer<2**64
            if t:
                stale=evaluate(old,kind,(point,masks))
                changed+=answer!=stale
                if kind==1:
                    masked+=1
                    other+=answer%256!=stale%256
            old=costs
            values.append(kind+(point<<32))
            values.extend(sum(masks[i+j]<<(16*j) for j in range(4)) for i in (0,4))
            values.append(answer)
        for v in values:
            for part in (v&0xffffffff,v>>32):
                h=((h^part)*16777619)&0xffffffff
    return [n,step,f,120,4 if step==1 else 6,*counts,h,changed,masked,other,0,0]


def parse(boot):
    bounds(boot['stack'])
    assert boot['ro']<=61568
    lines=iter(boot['serial'].splitlines())
    assert next(lines)=='OK'
    def row():
        return list(map(int,next(lines).split()))
    for n in (32,64):
        for step,schedule in ((1,'layer'),(n.bit_length()-1,'stage')):
            for f,label in enumerate(('uniform','planted')):
                header=row()
                assert header[:-2]==oracle(boot['seed'],n,step,f)
                inv=header[-2]*2**32+header[-1]
                arms={}
                for i in range(header[4]):
                    arm,*raw=row()
                    assert i==arm and len(raw)==14
                    v=[a*2**32+b for a,b in zip(raw[::2],raw[1::2])]
                    assert min(v)>0 and inv>0
                    arms[NAMES[i]]=dict(zip(('setup','moves','delivery','run','output','scan','all_scans'),v))
                    arms[NAMES[i]].update(task=sum(v[:4]),total=sum(v[:6]),always=sum(v[:5])+v[6])
                yield f'19841-19846-{n}-{schedule}-{label}',(header[5:8]+header[9:12],inv,arms)
    assert list(lines)==['PASS']


def metrics(groups):
    counts,inv,arms=zip(*groups)
    cnt=list(map(sum,zip(*counts)))
    names=list(arms[0])
    ticks={a:{k:median(row[a][k] for row in arms)/120 for k in arms[0][a]} for a in names}
    def ratios(numerator,denominator,key):
        return [min(x[a][key] for a in numerator)/min(x[a][key] for a in denominator) for x in arms]
    # A rebuild uses the read-only source each time. Live, words and
    # phase all retain sufficient state across observations.
    updates=[a for a in names if a not in ('replay','from_tile')]
    rebuild=[a for a in names if a not in updates]
    out=dict(counts=cnt,ticks=ticks,inverse=median(inv)/120,
             returned=median(x['live']['total']+v for x,v in zip(arms,inv))/120,
             winners=[min(x,key=lambda a:x[a]['total']) for x in arms],
             direct=[min(names[1:],key=lambda a:x[a]['total']) for x in arms])
    for k in ('total','task','always'):
        out[k]=ratios(['live'],names[1:],k)
        out[k+'_carry']=ratios(updates,rebuild,k)
        out[k+'_live_rebuild']=ratios(['live'],rebuild,k)
    for a in names[1:]:
        out['vs_'+a]=ratios(['live'],[a],'total')
    return out


def score():
    data=json.loads(RAW.read_text())
    assert all(sha(HERE/f)==h for f,h in data['sources'].items())
    assert [b['seed'] for b in data['boots']]==list(SEEDS)
    assert len({b['elf'] for b in data['boots']})==6
    assert (HERE/'defer_data.inc').read_text()==generate()
    plan=json.loads(PLAN.read_text())
    samples={k:[] for k in plan['holdouts']}
    for boot in data['boots']:
        for k,row in parse(boot):
            samples[k].append(row)
    rows,summary={},{}
    resources=dict(clean_bytes=256,dirty_bits=0,readonly_bytes=max(b['ro'] for b in data['boots']))
    for key,blocks in samples.items():
        assert len(blocks)==6
        detail=summary[key]=metrics(blocks)
        med=median(detail['total'])
        margin=max(abs(v-med) for v in detail['total'])
        cnt=detail['counts']
        signal=cnt[3]/(sum(cnt[:3])-720)
        print(key,round(med,4),round(margin,4),'carry',round(median(detail['total_carry']),4),
              'candidate vs rebuild',round(median(detail['total_live_rebuild']),4),
              detail['winners'],cnt)
        rows[key]=dict(baseline=dict(value=1,costs=resources),
                       candidate=dict(value=med,costs=resources),uncertainty=margin,
                       valid=True,signal=signal,noise=0)
    return dict(plan_sha256=sha(PLAN),trials=['mask_order_updates'],rows=rows),summary


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['--record'],['--verify']):
        raise SystemExit('Use python3 -B evolve.py --verify')
    def record(path,obj):
        doc=json.dumps(obj,indent=2)+'\n'
        if sys.argv[1]=='--record':
            with path.open('x') as out:
                out.write(doc)
        else:
            assert doc==path.read_text()
    pairs,summary=score()
    record(PAIRS,pairs)
    record(SUMMARY,summary)
    record(RESULT,dict(evidence=str(PAIRS.relative_to(LAB)),sha256=sha(PAIRS),
                       replay='python3 -B '+str((HERE/'evolve.py').relative_to(LAB))+' --verify',
                       limits='Same evolving input at two fixed observation schedules, stages 2 through 9. Raw SHA256 '+sha(RAW)))
