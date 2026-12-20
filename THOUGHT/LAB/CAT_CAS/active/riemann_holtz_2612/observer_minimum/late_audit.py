"""Replay serial observations from block inversion subsets, without the timing driver.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B late_audit.py
"""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
import json
import sys

from bend_audit import generator,words,sha
from defer_audit import prepare,blocks

HERE=Path(__file__).resolve().parent
GATE=HERE.parents[3]/'_research/gates/observer-minimum'
ARMS=('wait','tiles','keys','flat','field')
TYPES=('point','minimum','sum')


def advance(x,n,base,digits):
    # The lower and upper truth tables here are from enumerated flip sets.
    low=([octet[v] for v in x.to_bytes(n//8,'little')] if digits is None else
         [upper[8,key] for key in blocks(digits)])
    scores=[0]*(2*n)
    for i in range(8):
        add,key=base,0
        for row in reversed(low):
            a,b=row[2*i:2*i+2]
            add+=min(a,b)
            key=3*key+(0 if a<b else 2 if b<a else 1)
        for j,c in enumerate(upper[n//8,key]):
            scores[(j//2)*16+2*i+j%2]=c+add
    pairs=list(zip(scores[::2],scores[1::2]))
    return scores,sum(min(a,b) for a,b in pairs),tuple(1+(a>b)-(a<b) for a,b in pairs)


def exhaust():
    for depth in (2,8):
        images=set()
        classes=defaultdict(list)
        freq=defaultdict(Counter)
        example=None
        for x in range(65536):
            base,digits=0,None
            for _ in range(depth):
                costs,base,digits=advance(x,16,base,digits)
            images.add(bytes(digits))
            key=(costs.index(min(costs)),min(costs))
            if classes[key] and example is None:
                old,first=classes[key][0]
                k=next(j for j in range(32) if costs[j]!=first[j])
                example=(key,old,x,k,first[k],costs[k])
            if not classes[key]:
                classes[key].append((x,costs))
            for j,c in enumerate(costs):
                freq[key,j][c]+=1
        assert len(images)==65536 and example
        print('16 sites',depth,'stages, fields',len(images),'winners',len(classes),
              'optimal winner-only point hits',sum(max(c.values()) for c in freq.values()),
              'of',65536*32,'example',example,flush=True)


def replay(seed,n,r,f):
    inputs=generator(seed+n*149+r*467+f*1049)
    draws=generator(0xb394a863^(seed*719+n*901+r*2503+f*3719))
    redraws=generator(0x762d181b+seed*937+n*7079+r*739+f*1223)
    patterns=words(n)
    sig=2166136261
    counts=[[0,0,0] for _ in TYPES]
    for _ in range(384):
        if f:
            x=patterns[next(inputs)%(2*n)]
            flipped=0
            while flipped.bit_count()!=n//8:
                flipped|=1<<(next(inputs)%n)
            x^=flipped
        else:
            x=sum(next(inputs)<<(32*i) for i in range(n//32))
        base,digits=0,None
        for _ in range(r):
            costs,base,digits=advance(x,n,base,digits)
        raw=list(x.to_bytes(8,'little'))
        first=generator(next(draws))
        kind=next(first)%3
        answers=[]
        for src in (first,generator(next(redraws))):
            point=next(src)%(2*n)
            masks=[next(src)&((1<<(n//4))-1) for j in range(8)]
            if sum(masks)==0:
                masks[0]=1
            legal=[16*(slot//2)+2*i+slot%2 for i,v in enumerate(masks)
                   for slot in range(n//4) if v>>slot&1]
            if kind==0:
                answer=costs[point]
                erased=min(costs)
            elif kind==1:
                answer=min(costs[j]*256+j for j in legal)
                erased=256*min(costs)+min(legal)
            else:
                answer=sum(costs[j] for j in legal)
                erased=len(legal)*min(costs)
            if not answers:
                counts[kind][2]+=answer!=erased
            answers.append(answer)
            for value,width in [(kind,4),(point,4)]+[(m,2) for m in masks]+[(answer,8)]:
                raw.extend(value.to_bytes(width,'little'))
        counts[kind][0]+=1
        counts[kind][1]+=answers[0]!=answers[1]
        for off in range(0,len(raw),4):
            sig=((sig^int.from_bytes(raw[off:off+4],'little'))*16777619)%2**32
    return sig,counts


def audit():
    receipt=json.loads((GATE/'017.result.json').read_text())
    raw=HERE/'late_boots.json'
    assert receipt['limits'].endswith(sha(raw))
    evidence=HERE/'late_pairs.json'
    assert sha(evidence)==receipt['sha256']
    pairs=json.loads(evidence.read_text())
    assert pairs['plan_sha256']==sha(GATE/'017.plan.json')
    data=json.loads(raw.read_text())
    stats=json.loads((HERE/'late_costs.json').read_text())
    assert [b['seed'] for b in data['boots']]==list(range(17621,17627))
    table=['# Late question timing ledger','','FRAME: calibration','CARRIER: software_orbit',
           'REPRO: python3 -B late_audit.py','Research-Gate: diagnostic timings for observer-minimum/017','',
           'Guest counter ticks per job. Each cell reports medians over six boots.',
           'Task includes setup, question delivery and post-reveal latency. Total',
           'includes the same integrity checks for each method. Each median uses',
           'the paired tasks from one boot before pooling, so columns need not add.',
           'Per-question splits are descriptive. See the [report](LATE.md).','']
    comparisons=defaultdict(list)
    for cell in range(8):
        n=(32,64)[cell//4]
        r=(2,8)[cell//2%2]
        f=cell%2
        label=('uniform','planted')[f]
        key=f'17621-17626-{n}-{r}-{label}'
        rows=defaultdict(list)
        for boot in data['boots']:
            begin,*serial,end=boot['serial'].splitlines()
            assert (begin,len(serial),end)==('OK',24,'PASS')
            h,counts=replay(boot['seed'],n,r,f)
            for j,name in enumerate(TYPES):
                line=list(map(int,serial[3*cell+j].split()))
                count,changed,wrong=counts[j]
                assert line[:5]==[n,r,f,j,count]
                assert line[47:]==[h,0,0,changed,wrong]
                times=[hi*2**32+lo for hi,lo in zip(line[5:47:2],line[6:47:2])]
                rows[name].append([count,changed,wrong,*times])
            rows['mixed'].append(list(map(sum,zip(*(rows[name][-1] for name in TYPES)))))
        table.extend([f'## {n} sites, {r} stages, {label}','',
                      '| Question | Method | Prep | Delivery | Late | Task | Checks | Total |',
                      '|---|---|---:|---:|---:|---:|---:|---:|'])
        for name in ('mixed',*TYPES):
            block=stats[key][name]
            b=rows[name]
            assert [sum(col) for col in list(zip(*b))[:3]]==[block[k] for k in ('jobs','changed','wrong')]
            assert block['inverse']==median(x[-1]/x[0] for x in b)
            total=[]
            for j,arm in enumerate(ARMS):
                t=[x[3+4*j:7+4*j] for x in b]
                per=[(*v[:3],sum(v[:3]),v[3],sum(v)) for v in t]
                total.append([sum(v) for v in t])
                values=[median(x/y[0] for x,y in zip(col,b)) for col in zip(*per)]
                assert values==[block['ticks'][k][j] for k in ('prep','delivery','late','job','checks','total')]
                table.append(f'| {name} | {arm} | '+' | '.join(f'{z:,.1f}' for z in values)+' |')
            assert block['field_with_return']==median((x[-1]+y)/x[0] for x,y in zip(b,total[-1]))
            for i,x in enumerate(b):
                paid=[a[i] for a in total]
                assert block['winner'][i]==ARMS[paid.index(min(paid))]
                assert block['direct'][i]==ARMS[paid.index(min(paid[:-1]))]
                for which,v in [('total',paid),('late',x[5:-1:4]),('job',[t-u for t,u in zip(paid,x[6:-1:4])])]:
                    assert v[-1]/min(v[:-1])==block[which][i]
                    if name=='mixed':
                        for start,label in enumerate(('all direct','prepared','keys or flat')):
                            comparisons[which,label].append(v[-1]/min(v[start:-1]))
                    for j,a in enumerate(ARMS[:-1]):
                        if j<3:
                            assert v[-1]/v[j]==block[which+'_vs_'+a][i]
                        if name=='mixed':
                            comparisons[which,a].append(v[-1]/v[j])
        m=stats[key]['mixed']
        row=pairs['rows'][key]
        p=median(m['total'])
        assert p==row['candidate']['value'] and row['uncertainty']==max(abs(x-p) for x in m['total'])
        assert row['signal']==m['changed']/m['jobs'] and m['jobs']==2304
        table.extend(['',f"Additional inverse cost {m['inverse']:,.1f} ticks. Total with return {m['field_with_return']:,.1f}.",'',
                      '| Seed | Best total direct | Field / direct total | Field / direct task | Field / direct latency |',
                      '|---|---|---:|---:|---:|'])
        for i,seed in enumerate(range(17621,17627)):
            table.append(f"| {seed} | {m['direct'][i]} | {m['total'][i]:.4f} | {m['job'][i]:.4f} | {m['late'][i]:.4f} |")
        table.append('')
        print(key,'total, spread, job, latency',*(round(x,4) for x in (p,row['uncertainty'],median(m['job']),median(m['late']))),flush=True)
    for k,v in sorted(comparisons.items()):
        print(k,median(v),sum(x<1 for x in v))
    return '\n'.join(table)


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Use python3 -B late_audit.py')
    octet,upper=prepare()
    content=audit()
    exhaust()
    path=HERE/'LATE_TABLES.md'
    if sys.argv[1:]:
        with path.open('x') as out:
            out.write(content)
    else:
        assert path.read_text()==content
