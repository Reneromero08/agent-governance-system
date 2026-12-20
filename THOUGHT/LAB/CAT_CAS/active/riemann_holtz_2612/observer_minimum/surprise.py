"""Check hidden streams and score paired timings.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B surprise.py --verify
"""
from statistics import median
import json
import sys
from surprise_guest import HERE,LAB,PLAN,RAW,PAIRS,RESULT,SUMMARY,SEEDS,NAMES,bounds,sha
from late import stream,evaluate
from defer import stage
from evolve import motion
from defer_constants import generate

LAWS=('sparse','dense','burst','boundary')
FIELDS=('setup','clock','delivery','service','output','finish','scan','inverse')
CASES=112


def oracle(seed,n):
    lg=n.bit_length()-1
    data=stream(seed+907*n)
    stats=[[0,0,0,0,2166136261,0,2166136261,0,0,0] for law in LAWS]
    def fold(h,v):
        for part in (v%2**32,v>>32):
            h=((h^part)*16777619)%2**32
        return h
    for job in range(CASES):
        if job%2:
            tag=next(data)%(2*n)
            x=sum((((tag//2&j).bit_count()+tag)%2)<<j for j in range(n))
            flips=set()
            while len(flips)<n//8:
                flips.add(next(data)%n)
            x^=sum(1<<i for i in flips)
        else:
            x=next(data)+((next(data)<<32) if n==64 else 0)
        q=stage(stage([((x>>j)&1,1-((x>>j)&1)) for j in range(n)]))
        initial=0xc4b12a6d^(seed*7291+n*5101+job*0x2571c)
        key=0x72c9ad67^(seed*21179+n*1087+job*0xadd3b)
        cut=1+(initial^key)%(7*lg-1)
        times=stream(initial)
        busy=False
        before=[s[3] for s in stats]
        for s in stats:
            for slot in (4,6):
                s[slot]=fold(s[slot],x)
        for t in range(7*lg+1):
            if t:
                q=motion(q,1<<((t-1)%lg))
            costs=[v for row in q for v in row]
            busy^=next(times)%8==0
            u=next(times)
            arrived=(u%16==0,u%4!=0,u%8!=0 if busy else u%32==0,u%64==0 if t%lg else u%4!=0)
            for ctrl in (0,1):
                flip=bool(ctrl and t>cut)
                qseed=((key+0x9e3779b9*t)%2**32)^(0x34dcba17 if flip else 0)
                assert qseed
                src=stream(qseed)
                kind=next(src)%3
                point=next(src)%(2*n)
                masks=[next(src)%(1<<(n//4)) for j in range(8)]
                if not any(masks):
                    masks[0]=1
                ans=evaluate(costs,kind,(point,masks))
                assert 0<=ans<2**64
                words=[t+(kind<<32),point]
                words.extend(sum(masks[i+j]<<(16*j) for j in range(4)) for i in (0,4))
                for hit,s in zip(arrived,stats):
                    if hit==flip:
                        continue
                    s[3+2*ctrl]+=1
                    for v in [*words,ans]:
                        s[4+2*ctrl]=fold(s[4+2*ctrl],v)
                    if not ctrl:
                        s[kind]+=1
                        if t:
                            s[7]+=1
                            s[8]+=ans!=evaluate(old,kind,(point,masks))
            old=costs
        for b,s in zip(before,stats):
            s[9]+=s[3]==b
    return stats


def percentile(bins):
    count=0
    for i,num in enumerate(bins):
        count+=num
        if 100*count>=95*sum(bins):
            assert i<256
            return 256*(i+1)
    raise AssertionError('missing latency samples')


def parse(boot):
    bounds(boot['stack'])
    assert boot['ro']<=61568
    lines=iter(boot['serial'].splitlines())
    assert next(lines)=='OK'
    def row():
        return list(map(int,next(lines).split()))
    for n in (32,64):
        for law,counts in enumerate(oracle(boot['seed'],n)):
            head=row()
            assert head==[n,law,CASES,*counts,0,0],(head,counts)
            arms=[]
            for i,name in enumerate(NAMES):
                obs=row()
                assert len(obs)==278 and obs[0]==i
                v=[a*2**32+b for a,b in zip(obs[1:17:2],obs[2:17:2])]
                opens,closes,quiet,late=obs[17:21]
                bins=obs[21:]
                assert min(v)>0 and sum(bins)==counts[3] and quiet+counts[3]==CASES*(7*(n.bit_length()-1)+1)
                assert closes<=opens<=late<=counts[3]
                total=sum(v[:7])
                arms.append(dict(**dict(zip(FIELDS,v)),task=total-v[4]-v[6],total=total,
                                 returned=total+v[7],p95=percentile(bins),
                                 opens=opens,closes=closes,late=late,bins=bins))
            yield f'20951-20956-{n}-{LAWS[law]}',(counts,arms)
    assert list(lines)==['PASS']


def metrics(groups):
    counts,arms=zip(*groups)
    cnt=list(map(sum,zip(*counts)))
    detail={}
    for i,name in enumerate(NAMES):
        v=[row[i] for row in arms]
        detail[name]={k:median(x[k] for x in v)/CASES for k in (*FIELDS,'task','total','returned')}
        detail[name].update({k:sum(x[k] for x in v) for k in ('opens','closes','late')})
        detail[name]['p95_upper']=percentile(list(map(sum,zip(*(x['bins'] for x in v)))))
    out=dict(counts=cnt,ticks=detail)
    for key in ('total','task','returned'):
        out[key]=[]
        for batch in arms:
            t=[x[key] for x in batch]
            out[key].append(min(t[5:])/min(t[:5]))
    out['times']=[[x['total'] for x in batch] for batch in arms]
    out['winner']=[NAMES[t.index(min(t))] for t in out['times']]
    out['direct']=[NAMES[t.index(min(t[:5]))] for t in out['times']]
    out['adaptive']=[NAMES[t.index(min(t[5:]),5)] for t in out['times']]
    return out


def score():
    data=json.loads(RAW.read_text())
    assert all(sha(HERE/f)==h for f,h in data['sources'].items())
    assert [b['seed'] for b in data['boots']]==list(SEEDS)
    assert len({b['elf'] for b in data['boots']})==6
    assert (HERE/'defer_data.inc').read_text()==generate()
    samples={k:[] for k in json.loads(PLAN.read_text())['holdouts']}
    for boot in data['boots']:
        for key,row in parse(boot):
            samples[key].append(row)
    rows,summary={},{}
    resources=dict(clean_bytes=256,dirty_bits=0,readonly_bytes=max(b['ro'] for b in data['boots']))
    for key,blocks in samples.items():
        assert len(blocks)==6
        d=summary[key]=metrics(blocks)
        med=median(d['total'])
        margin=max(abs(v-med) for v in d['total'])
        c=d['counts']
        print(key,round(med,4),round(margin,4),d['winner'],c)
        rows[key]=dict(baseline=dict(value=1,costs=resources),
                       candidate=dict(value=med,costs=resources),uncertainty=margin,
                       valid=True,signal=c[8]/c[7],noise=0)
    return dict(plan_sha256=sha(PLAN),trials=list(NAMES[5:]),rows=rows),summary


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['--record'],['--verify']):
        raise SystemExit('Use python3 -B surprise.py --verify')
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
                       replay='python3 -B '+str((HERE/'surprise.py').relative_to(LAB))+' --verify',
                       limits='Hidden clocks and late questions. Exact terminal state required. Raw SHA256 '+sha(RAW)))
