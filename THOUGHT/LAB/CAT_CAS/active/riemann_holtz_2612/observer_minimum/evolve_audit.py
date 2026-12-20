"""Enumerate local inversions to reconstruct independent partial and whole stages.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B evolve_audit.py
"""
from collections import Counter
from pathlib import Path
from statistics import median
import json
import sys

from bend_audit import generator,words,sha
import late_audit

HERE=Path(__file__).resolve().parent
GATE=HERE.parents[3]/'_research/gates/observer-minimum'
NAMES='live natural rotated replay from_tile phase'.split()


def trajectory(x,n):
    _,base,digits=late_audit.advance(x,n,0,None)
    costs,_,_=late_audit.advance(x,n,base,digits)
    yield costs
    for _ in range(7):
        # Reconstruct each observed layer directly from the start of
        # its stage by solving disjoint aligned blocks of that width.
        pairs=list(zip(costs[::2],costs[1::2]))
        width=2
        while width<=n:
            costs=[]
            for i in range(0,n,width):
                p=pairs[i:i+width]
                h=sum(min(a,b) for a,b in p)
                d=[1+(a>b)-(a<b) for a,b in p]
                if width<=8:
                    key=sum(v*3**j for j,v in enumerate(d))
                    costs.extend(h+v for v in late_audit.upper[width,key])
                else:
                    costs.extend(late_audit.advance(0,width,h,d)[0])
            yield costs
            width*=2


def fixture(seed,n,f):
    source=generator(seed+n*401+2851*f)
    patterns=words(n)
    for job in range(120):
        if f:
            x=patterns[next(source)%(2*n)]
            flips=0
            while flips.bit_count()<n//8:
                flips|=1<<(next(source)%n)
            x^=flips
        else:
            x=sum(next(source)<<(i*32) for i in range(n//32))
        yield x,0x31872bab^(seed*9239+n*463+f*2579+job*0x78fba1)


def ask(p,kind,k,tags):
    if kind==0:
        return p[k]
    if kind==1:
        return min(p[t]*256+t for t in tags)
    return sum(p[t] for t in tags)


def regenerate(seed,n,f):
    lg=n.bit_length()-1
    counts={s:[0,0,0,2166136261,0,0,0] for s in (1,lg)}
    def record(s,values):
        h=counts[s][3]
        for u in values:
            h=((h^u)*16777619)%2**32
        counts[s][3]=h
    for x,start in fixture(seed,n,f):
        last={}
        for s in counts:
            record(s,[x%2**32,x//2**32])
        for t,p in enumerate(trajectory(x,n)):
            src=generator((start+t*2654435769)%2**32)
            kind=next(src)%3
            k=next(src)%(2*n)
            masks=[next(src)&(2**(n//4)-1) for _ in range(8)]
            if not any(masks):
                masks[0]=1
            tags=[16*(j//2)+2*i+j%2 for i,m in enumerate(masks) for j in range(n//4) if m>>j&1]
            value=ask(p,kind,k,tags)
            raw=[kind,k]+[u+65536*v for u,v in zip(masks[::2],masks[1::2])]+[value%2**32,value//2**32]
            for s,cnt in counts.items():
                if t%s:
                    continue
                cnt[kind]+=1
                record(s,raw)
                if t:
                    old=ask(last[s],kind,k,tags)
                    cnt[4]+=old!=value
                    if kind==1:
                        cnt[5]+=1
                        cnt[6]+=(old%256!=value%256)
                last[s]=p
    return counts


def audit():
    late_audit.octet,late_audit.upper=late_audit.prepare()
    receipt=json.loads((GATE/'019.result.json').read_text())
    raw=HERE/'evolve_boots.json'
    assert receipt['limits'].endswith(sha(raw))
    pairs=HERE/'evolve_pairs.json'
    assert sha(pairs)==receipt['sha256']
    gate=json.loads(pairs.read_text())
    assert gate['plan_sha256']==sha(GATE/'019.plan.json')
    stats=json.loads((HERE/'evolve_costs.json').read_text())
    boots=json.loads(raw.read_text())['boots']
    assert [b['seed'] for b in boots]==list(range(19841,19847))
    table=['# Evolving field timing ledger','','FRAME: calibration','CARRIER: software_orbit',
           'REPRO: python3 -B evolve_audit.py','Research-Gate: diagnostic mixed trajectory timing for trial 019','',
           'Guest counter ticks per trajectory. Each column is a median of six boot means.',
           'Motion includes recomputation where applicable. Task sums setup, motion, delivery',
           'and readout. Total adds output checks and one final integrity scan. All charges',
           'every scan. The inverse is separate. See [report](EVOLVE.md) for methods.','']
    logs={}
    for boot in boots:
        lines=boot['serial'].splitlines()
        assert lines[0]=='OK' and lines[-1]=='PASS' and len(lines)==50
        data=iter(lines[1:-1])
        for n in (32,64):
            expected=[regenerate(boot['seed'],n,f) for f in (0,1)]
            for step,schedule in [(1,'layer'),(n.bit_length()-1,'stage')]:
                for f,label in enumerate(('uniform','planted')):
                    k=f'19841-19846-{n}-{schedule}-{label}'
                    head=list(map(int,next(data).split()))
                    num=4 if step==1 else 6
                    assert head[:-2]==[n,step,f,120,num,*expected[f][step],0,0]
                    arms=[]
                    for i in range(num):
                        line=list(map(int,next(data).split()))
                        assert line[0]==i and len(line)==15
                        a,b,c,d,e,g,h=[u*4294967296+v for u,v in zip(line[1::2],line[2::2])]
                        job=a+b+c+d
                        arms.append([a,b,c,d,job,e,g,job+e+g,job+e+h])
                    logs.setdefault(k,[]).append((arms,head[-2]*2**32+head[-1],head[5:8]+head[9:12]))
        assert not list(data)
        print('Independent trajectories and paired questions checked',boot['seed'],flush=True)
    for key,blocks in logs.items():
        st=stats[key]
        arms,inv,counters=zip(*blocks)
        assert st['counts']==list(map(sum,zip(*counters)))
        names=NAMES[:len(arms[0])]
        table.extend(['## '+key[12:],'',
                      '| Method | Setup | Motion | Delivery | Readout | Task | Output | Scan | Total | All |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for i,name in enumerate(names):
            ticks=[median(col)/120 for col in zip(*(b[i] for b in arms))]
            assert ticks==[st['ticks'][name][k] for k in ('setup','moves','delivery','run','task','output','scan','total','always')]
            table.append('| '+name+' | '+' | '.join(f'{t:,.1f}' for t in ticks)+' |')
        assert st['inverse']==median(inv)/120
        assert st['returned']==median(v+b[0][7] for b,v in zip(arms,inv))/120
        table.extend(['',f"Optional inverse {st['inverse']:,.1f} ticks. Live total with return {st['returned']:,.1f}.",'',
                      '| Seed | Best direct | Live / direct | Live / rebuild | Fastest update / rebuild |',
                      '|---|---|---:|---:|---:|'])
        for j,b in enumerate(arms):
            for col,metric in [(4,'task'),(7,'total'),(8,'always')]:
                t=[m[col] for m in b]
                rebuild=min(t[3:5])
                updated=min(t[:3]+t[5:])
                assert st[metric][j]==t[0]/min(t[1:])
                assert st[metric+'_carry'][j]==updated/rebuild
                assert st[metric+'_live_rebuild'][j]==t[0]/rebuild
            v=[m[7] for m in b]
            assert names[v.index(min(v))]==st['winners'][j]
            assert names[1+v[1:].index(min(v[1:]))]==st['direct'][j]
            for i in range(1,len(v)):
                assert st['vs_'+names[i]][j]==v[0]/v[i]
            table.append(f"| {19841+j} | {st['direct'][j]} | {st['total'][j]:.4f} | {st['total_live_rebuild'][j]:.4f} | {st['total_carry'][j]:.4f} |")
        table.append('')
        row=gate['rows'][key]
        assert row['candidate']['value']==median(st['total'])
        assert row['uncertainty']==max(abs(v-median(st['total'])) for v in st['total'])
        assert row['signal']==st['counts'][3]/(sum(st['counts'][:3])-720)
    for schedule in ('layer','stage'):
        rows=[x for key,x in stats.items() if schedule in key]
        print(schedule,Counter(sum([x['winners'] for x in rows],[])),list(map(sum,zip(*(x['counts'] for x in rows)))))
        for key in ('total','total_carry','total_live_rebuild','task_carry','always_carry'):
            ratios=sum([x[key] for x in rows],[])
            print(key,median(ratios),sum(v<1 for v in ratios))
    return '\n'.join(table)


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Use python3 -B evolve_audit.py')
    text=audit()
    path=HERE/'EVOLVE_TABLES.md'
    if sys.argv[1:]:
        with path.open('x') as out:
            out.write(text)
    else:
        assert text==path.read_text()
