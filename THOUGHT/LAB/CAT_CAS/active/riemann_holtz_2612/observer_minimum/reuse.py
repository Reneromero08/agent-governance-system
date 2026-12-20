"""Cost every measured stopping time from the guest counters.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B reuse.py --verify
"""
from collections import Counter,defaultdict
import json
from statistics import median
import sys
from reuse_guest import (LAB,HERE,PLAN,RAW,PAIRS,RESULT,SUMMARY,SEEDS,NAMES,bounds,sha)
from late import stream,evaluate
from defer import stage
from defer_constants import generate

ARMS=NAMES+('expanded','rebuild')
DIRECT=(0,1,2,3,5)
HORIZON=64
CASES=112


def replay(seed,n,r,f):
    data=stream(seed+263*n+593*r+2273*f)
    questions=stream(0x7931ab59^(seed*13337+n*3109+r*2591+f*5741))
    h=2166136261
    kinds=[0]*3
    for _ in range(CASES):
        if f:
            tag=next(data)%(2*n)
            x=sum((((tag//2&j).bit_count()+tag)%2)<<j for j in range(n))
            flips=set()
            while len(flips)<n//8:
                flips.add(next(data)%n)
            x^=sum(1<<i for i in flips)
        else:
            x=next(data)+((next(data)<<32) if n==64 else 0)
        q=[((x>>j)&1,1-((x>>j)&1)) for j in range(n)]
        for _ in range(r):
            q=stage(q)
        costs=[v for row in q for v in row]
        values=[x]
        for _ in range(HORIZON):
            kind=next(questions)%3
            kinds[kind]+=1
            point=next(questions)%(2*n)
            masks=[next(questions)%(1<<(n//4)) for j in range(8)]
            if not any(masks):
                masks[0]=1
            out=evaluate(costs,kind,(point,masks))
            values.append(kind+(point<<32))
            values.extend(sum(masks[i+j]<<(16*j) for j in range(4)) for i in (0,4))
            values.append(out)
        for v in values:
            for part in (v&0xffffffff,v>>32):
                h=((h^part)*16777619)&0xffffffff
    return [n,r,f,CASES,HORIZON,*kinds,h,0,0]


def parse(boot):
    bounds(boot['stack'])
    assert boot['ro']<=61568
    lines=iter(boot['serial'].splitlines())
    assert next(lines)=='OK'
    def row():
        return list(map(int,next(lines).split()))
    def wide(raw):
        assert len(raw)%2==0
        return [a*2**32+b for a,b in zip(raw[::2],raw[1::2])]
    for n in (32,64):
        for r in (2,8):
            for f,name in enumerate(('uniform','planted')):
                meta=row()
                assert meta[:-2]==replay(boot['seed'],n,r,f)
                inverse,=wide(meta[-2:])
                series=[]
                for i in range(len(ARMS)):
                    header=row()
                    assert header[0]==i
                    prep,=wide(header[1:])
                    delivery=run=output=scans=0
                    curve=[]
                    for _ in range(HORIZON):
                        d,x,y,z=wide(row())
                        assert min(d,x,y,z,prep,inverse)>0
                        delivery+=d
                        run+=x
                        output+=y
                        scans+=z
                        task=prep+delivery+run
                        curve.append(dict(prep=prep,delivery=delivery,run=run,output=output,
                                          scan=z,task=task,total=task+output+z,always=task+output+scans))
                    series.append(curve)
                yield f'18731-18736-{n}-{r}-{name}',(meta[5:8],inverse,list(zip(*series)))
    assert list(lines)==['PASS']


def stats(batches):
    # Each batch is one boot and cell. No per-question switching.
    comp=defaultdict(list)
    wins=Counter()
    for b in batches:
        for key in ('total','task','always'):
            t=[a[key] for a in b]
            best=min(t[i] for i in DIRECT)
            partial=min(t[:3])
            comp[key].append(t[4]/best)
            comp[key+'_full'].append(min(t[3:6])/partial)
            if key=='total':
                wins[ARMS[t.index(min(t[:6]))]]+=1
                for i in (*DIRECT,6):
                    comp[ARMS[i]].append(t[4]/t[i])
                comp['partial'].append(t[4]/partial)
                comp['expanded_partial'].append(t[5]/partial)
    return dict(medians={k:median(v) for k,v in comp.items()},
                wins=dict(wins),full_wins=sum(x<1 for x in comp['total_full']),
                ratios=comp['total'],full_ratios=comp['total_full'])


def crossings(curve):
    def first(items):
        return next((j+1 for j,x in enumerate(items) if x<1),None)
    def stable(items):
        last=max((i for i,x in enumerate(items,1) if x>=1),default=0)
        return last+1 if last<len(items) else None
    def marks(seq):
        return [first(seq),stable(seq)]
    return {k:marks([p['medians'][k] for p in curve]) for k in curve[0]['medians']}


def bound(ratios):
    center=median(ratios)
    return center+max(abs(x-center) for x in ratios)


def score():
    data=json.loads(RAW.read_text())
    assert all(sha(HERE/f)==h for f,h in data['sources'].items())
    assert [b['seed'] for b in data['boots']]==list(SEEDS)
    assert len({b['elf'] for b in data['boots']})==6
    assert (HERE/'defer_data.inc').read_text()==generate()
    plan=json.loads(PLAN.read_text())
    samples={k:[] for k in plan['holdouts']}
    for boot in data['boots']:
        for k,block in parse(boot):
            samples[k].append(block)
    cells={}
    rows={}
    resources=dict(clean_bytes=256,dirty_bits=0,readonly_bytes=max(b['ro'] for b in data['boots']))
    pooled=[[] for _ in range(HORIZON)]
    for k,blocks in samples.items():
        assert len(blocks)==6
        kinds,inverse,runs=zip(*blocks)
        curve=[]
        for j,batches in enumerate(zip(*runs)):
            pooled[j].extend(batches)
            curve.append(stats(batches))
        final=[b[-1] for b in runs]
        ticks={a:{item:median(b[i][item] for b in final)/CASES for item in final[0][i]}
               for i,a in enumerate(ARMS)}
        signal=1-sum(b[4]['task'] for b in final)/sum(b[6]['task'] for b in final)
        ratios=curve[-1]['ratios']
        med=median(ratios)
        margin=max(abs(t-med) for t in ratios)
        cells[k]=dict(counts=list(map(sum,zip(*kinds))),curve=curve,crossings=crossings(curve),
                      ticks=ticks,inverse=median(inverse)/CASES,
                      returned=median(b[4]['total']+v for b,v in zip(final,inverse))/CASES)
        rows[k]=dict(baseline=dict(value=1,costs=resources),
                     candidate=dict(value=med,costs=resources),uncertainty=margin,
                     valid=True,signal=signal,noise=0)
        print(k,'64',round(med,4),'spread',round(margin,4),'signal',round(signal,4),
              'packed',crossings(curve)['total'],'any full',crossings(curve)['total_full'])
    curve=[stats(b) for b in pooled]
    limits={key:[max(bound(cell['curve'][i][key]) for cell in cells.values())
                 for i in range(HORIZON)] for key in ('ratios','full_ratios')}
    summary=dict(cells=cells,pooled=curve,crossings=crossings(curve),upper=limits)
    print('pooled first and persistent',summary['crossings'])
    for name,z in limits.items():
        print(name,'repeatable',next((i+1 for i in range(len(z)) if max(z[i:])<1),None))
    return dict(plan_sha256=sha(PLAN),trials=['packed_stream'],rows=rows),summary


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['--record'],['--verify']):
        raise SystemExit('Use python3 -B reuse.py --verify')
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
                       replay='python3 -B '+str((HERE/'reuse.py').relative_to(LAB))+' --verify',
                       limits='One stationary input and up to 64 successive late questions per preparation. Raw SHA256 '+sha(RAW)))
