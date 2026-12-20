"""Independent score enumeration, raw counter audit and prefix tables.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B reuse_audit.py
"""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
import json
import sys
import late_audit
from bend_audit import generator,words,sha

HERE=Path(__file__).resolve().parent
GATE=HERE.parents[3]/'_research/gates/observer-minimum'
NAMES='wait tiles keys flat field expanded rebuild'.split()


def independent(seed,n,r,f):
    source=generator(seed+263*n+593*r+2273*f)
    qs=generator(0x7931ab59^(seed*13337+n*3109+r*2591+f*5741))
    patterns=words(n)
    kinds=[0,0,0]
    sig=2166136261
    for _ in range(112):
        if f:
            x=patterns[next(source)%(2*n)]
            flips=0
            while flips.bit_count()<n//8:
                flips|=1<<(next(source)%n)
            x^=flips
        else:
            x=sum(next(source)<<(32*i) for i in range(n//32))
        base,digits=0,None
        for _ in range(r):
            costs,base,digits=late_audit.advance(x,n,base,digits)
        raw=[x%(2**32),x>>32]
        for _ in range(64):
            kind=next(qs)%3
            kinds[kind]+=1
            target=next(qs)%(2*n)
            mask=[next(qs)&((1<<(n//4))-1) for i in range(8)]
            if sum(mask)==0:
                mask[0]=1
            if kind==0:
                ans=costs[target]
            else:
                indexes=[16*(j//2)+2*i+(j%2) for i,v in enumerate(mask)
                         for j in range(n//4) if v&(1<<j)]
                if kind==1:
                    ans=min(256*costs[t]+t for t in indexes)
                else:
                    ans=sum(costs[t] for t in indexes)
            raw.extend((kind,target))
            raw.extend(a+65536*b for a,b in zip(mask[::2],mask[1::2]))
            raw.extend((ans%2**32,ans>>32))
        for v in raw:
            sig=((sig^v)*16777619)%2**32
    return [n,r,f,112,64,*kinds,sig,0,0]


def read(boot):
    lines=boot['serial'].splitlines()
    assert lines[0]=='OK' and lines[-1]=='PASS' and len(lines)==3650
    def unpack(nums):
        return [v*4294967296+w for v,w in zip(nums[::2],nums[1::2])]
    for j in range(8):
        n=(32,64)[j//4]
        r=(2,8)[j//2%2]
        f=j%2
        start=1+456*j
        head=list(map(int,lines[start].split()))
        assert head[:-2]==independent(boot['seed'],n,r,f)
        methods=[]
        for i in range(7):
            ix=start+1+65*i
            hdr=list(map(int,lines[ix].split()))
            assert hdr[0]==i
            setup,=unpack(hdr[1:])
            components=list(zip(*(unpack(list(map(int,line.split()))) for line in lines[ix+1:ix+65])))
            send,query,check,scan=components
            samples=[]
            for m in range(1,65):
                task=setup+sum(send[:m])+sum(query[:m])
                total=task+sum(check[:m])+scan[m-1]
                samples.append(dict(total=total,task=task,always=total+sum(scan[:m-1]),
                                    delivery=sum(send[:m]),run=sum(query[:m]),prep=setup,
                                    output=sum(check[:m]),scan=scan[m-1]))
            methods.append(samples)
        label=('uniform','planted')[f]
        yield f'18731-18736-{n}-{r}-{label}',head[5:8],unpack(head[-2:])[0],list(zip(*methods))


def compare(batch):
    v=defaultdict(list)
    winners=Counter()
    for methods in batch:
        for k in ('total','task','always'):
            t=[a[k] for a in methods]
            v[k].append(t[4]/min(*t[:4],t[5]))
            v[k+'_full'].append(min(t[3:6])/min(t[:3]))
            if k=='total':
                winners[NAMES[t.index(min(t[:6]))]]+=1
                for i,name in enumerate(NAMES):
                    if i!=4:
                        v[name].append(t[4]/t[i])
                v['partial'].append(t[4]/min(t[:3]))
                v['expanded_partial'].append(t[5]/min(t[:3]))
                v['expanded_vs_rest'].append(t[5]/min(t[:5]))
    return v,winners


def validate(block,obs):
    v,winners=compare(block)
    assert winners==obs['wins']
    assert obs['ratios']==v['total'] and obs['full_ratios']==v['total_full']
    assert obs['full_wins']==sum(x<1 for x in v['total_full'])
    assert all(median(v[k])==val for k,val in obs['medians'].items())
    return v


def upper(v):
    m=median(v)
    return m+max(abs(t-m) for t in v)


def lasting(v,limit=1):
    return next((i+1 for i in range(64) if all(x<limit for x in v[i:])),None)


def audit():
    late_audit.octet,late_audit.upper=late_audit.prepare()
    receipt=json.loads((GATE/'018.result.json').read_text())
    raw=HERE/'reuse_boots.json'
    assert receipt['limits'].endswith(sha(raw))
    pairs=HERE/'reuse_pairs.json'
    assert sha(pairs)==receipt['sha256']
    gate=json.loads(pairs.read_text())
    assert gate['plan_sha256']==sha(GATE/'018.plan.json')
    stats=json.loads((HERE/'reuse_costs.json').read_text())
    data=json.loads(raw.read_text())
    cells=defaultdict(list)
    for seed,boot in enumerate(data['boots'],18731):
        assert boot['seed']==seed
        for key,kinds,inv,series in read(boot):
            cells[key].append((kinds,inv,series))
    assert len(cells)==8
    pool=[[] for _ in range(64)]
    worst=defaultdict(lambda:[0]*64)
    ledger=['# Reuse timing ledger','','FRAME: calibration','CARRIER: software_orbit',
            'REPRO: python3 -B reuse_audit.py','Research-Gate: diagnostic prefix accounting for trial 018','',
            'See [interpretation](REUSE.md). Each method row shows guest ticks per 64-question stream,',
            'taking the median of six boot means. Medians of sums need not equal sums of medians.',
            'Run includes deferred setup when applicable. Task includes prep, delivery and run.',
            'Total adds per-answer verification and one terminal scan. All charges every scan.','']
    for name,rows in cells.items():
        assert len(rows)==6
        info=stats['cells'][name]
        counts,inverse,series=zip(*rows)
        assert list(map(sum,zip(*counts)))==info['counts']
        assert info['inverse']==median(inverse)/112
        assert info['returned']==median(b[-1][4]['total']+u for b,u in zip(series,inverse))/112
        ledger.extend(['## '+name[12:],'','| Method | Prep | Delivery | Run | Task | Output | Scan | Total | All |',
                       '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for i,method in enumerate(NAMES):
            values=[]
            for k in ('prep','delivery','run','task','output','scan','total','always'):
                ticks=median(b[-1][i][k] for b in series)/112
                assert ticks==info['ticks'][method][k]
                values.append(ticks)
            ledger.append('| '+method+' | '+' | '.join(f'{v:,.1f}' for v in values)+' |')
        ledger.extend(['',f"Inverse only {info['inverse']:,.1f} ticks. Packed total with inverse {info['returned']:,.1f}.",''])
        for j,block in enumerate(zip(*series)):
            pool[j].extend(block)
            v=validate(block,info['curve'][j])
            for k,a in v.items():
                worst[k][j]=max(worst[k][j],upper(a))
        row=gate['rows'][name]
        assert row['candidate']['value']==median(v['total'])
        assert row['uncertainty']==max(abs(z-median(v['total'])) for z in v['total'])
        assert row['signal']==1-sum(b[-1][4]['task'] for b in series)/sum(b[-1][6]['task'] for b in series)
        print(name,'checked',flush=True)
    assert worst['total']==stats['upper']['ratios'] and worst['total_full']==stats['upper']['full_ratios']
    ledger.extend(['## Every stopping time','',
                   'Ratios are medians over 48 paired comparisons. Packed is compared with the fastest',
                   'direct rival, with separate columns for task only and charging every scan.',
                   'Best full uses the fastest complete array. Partial uses the fastest of wait,',
                   'tiles and keys. Upper is the worst cell median plus its own maximum deviation',
                   'after computing that sum separately for each cell. Wins count all six competing methods.','',
                   '| Questions | Packed / direct | Task | All scans | Best full / partial | Expanded / partial | Expanded / others | Expanded / partial upper | Packed wins | Expanded wins |',
                   '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    pooled=defaultdict(list)
    loo=defaultdict(list)
    for j,block in enumerate(pool):
        entry=stats['pooled'][j]
        v=validate(block,entry)
        for k,vals in v.items():
            pooled[k].append(median(vals))
            loo[k].append(max(median(t for i,t in enumerate(vals) if i%6!=omit) for omit in range(6)))
        cols=[median(v[k]) for k in ('total','task','always','total_full','expanded_partial','expanded_vs_rest')]
        cols.append(worst['expanded_partial'][j])
        ledger.append(f'| {j+1} | '+' | '.join(f'{x:.4f}' for x in cols)+
                      f" | {entry['wins'].get('field',0)} | {entry['wins'].get('expanded',0)} |")
    for k,vals in pooled.items():
        first=next((i+1 for i,t in enumerate(vals) if t<1),None)
        if k in stats['crossings']:
            assert [first,lasting(vals)]==stats['crossings'][k]
        print(k,'first, lasting, leave-one-boot-out lasting, strict, strict 5%, at 64',
              first,lasting(vals),lasting(loo[k]),lasting(worst[k]),lasting(worst[k],0.95),round(vals[-1],5))
    return '\n'.join(ledger)+'\n'


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Use python3 -B reuse_audit.py')
    text=audit()
    path=HERE/'REUSE_TABLES.md'
    if sys.argv[1:]:
        with path.open('x') as out:
            out.write(text)
    else:
        assert text==path.read_text()
