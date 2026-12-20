"""Check surprise observations by solving aligned blocks from each stage start.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B surprise_audit.py
"""
import json
from statistics import median
import sys

from bend_audit import generator,words,sha
from evolve_audit import GATE,HERE,trajectory,ask
import late_audit

NAMES='eager mask lazy checkpoint sticky local gap'.split()
LAWS='sparse dense burst boundary'.split()
FIELDS='setup clock delivery service output finish scan inverse task total returned'.split()


def expected(seed,n):
    lg=n.bit_length()-1
    source=generator(seed+n*907)
    patterns=words(n)
    counts=[[0,0,0,0,2166136261,0,2166136261,0,0,0] for _ in LAWS]
    changes=[[0,0] for _ in LAWS]
    events=[[[0,0,0,0] for _ in NAMES] for _ in LAWS]

    def append(row,index,values):
        for part in values:
            row[index]=((row[index]^part)*16777619)&0xffffffff

    for job in range(112):
        if job%2:
            x=patterns[next(source)%(2*n)]
            delta=0
            while delta.bit_count()<n//8:
                delta|=1<<(next(source)%n)
            x^=delta
        else:
            x=sum(next(source)<<(32*i) for i in range(n//32))
        for c in counts:
            for slot in (4,6):
                append(c,slot,[x&0xffffffff,x>>32])
        start=0xc4b12a6d^(seed*7291+n*5101+job*0x2571c)
        key=0x72c9ad67^(seed*21179+n*1087+job*0xadd3b)
        cut=1+(key^start)%(7*lg-1)
        clock=generator(start)
        on=0
        hits=[[] for _ in LAWS]
        for t,cost in enumerate(trajectory(x,n)):
            on^=int(next(clock)&7==0)
            r=next(clock)
            show=[r&15==0,r&3>0,r&7>0 if on else r&31==0,r&63==0 if t%lg else r&3>0]
            for ctrl in (0,1):
                changed=ctrl and t>cut
                rand=generator(((key+t*2654435769)&0xffffffff)^(0x34dcba17 if changed else 0))
                kind=next(rand)%3
                k=next(rand)%(2*n)
                masks=[next(rand)&(2**(n//4)-1) for _ in range(8)]
                if not any(masks):
                    masks[0]=1
                tags=[16*(j//2)+2*i+j%2 for i,m in enumerate(masks) for j in range(n//4) if m>>j&1]
                ans=ask(cost,kind,k,tags)
                raw=[t,kind,k,0]+[a+65536*b for a,b in zip(masks[::2],masks[1::2])]+[ans&0xffffffff,ans>>32]
                for i,c in enumerate(counts):
                    if show[i]==changed:
                        continue
                    c[3+2*ctrl]+=1
                    append(c,4+2*ctrl,raw)
                    if not ctrl:
                        hits[i].append(t)
                        c[kind]+=1
                        if t:
                            prior=ask(old,kind,k,tags)
                            c[7]+=1
                            c[8]+=ans!=prior
                            if kind==1:
                                changes[i][0]+=1
                                changes[i][1]+=ans%256!=prior%256
            old=cost
        for i,ts in enumerate(hits):
            counts[i][9]+=not ts
            inside=[t for t in ts if t%lg]
            stages={t//lg for t in inside}
            runs=sum(s-1 not in stages for s in stages)
            late=len(inside)+sum(t//lg-1 in stages for t in ts if not t%lg)
            op=[0,0,0,len(inside),int(bool(inside)),len(stages),runs]
            cl=[0,0,0,len(inside),0,len(stages),runs-int(6 in stages)]
            lag=[0,0,sum(t>0 for t in ts),len(inside),len(ts)-ts.index(inside[0]) if inside else 0,len(inside),late]
            for j,row in enumerate(events[i]):
                for m,v in enumerate((op[j],cl[j],7*lg+1-len(ts),lag[j])):
                    row[m]+=v
    return zip(counts,events,changes)


def p95(hist):
    need=(sum(hist)*95+99)//100
    for j,v in enumerate(hist):
        need-=v
        if need<=0:
            assert j<256
            return 256*(j+1)
    raise AssertionError


def audit():
    receipt=json.loads((GATE/'020.result.json').read_text())
    raw=HERE/'surprise_boots.json'
    assert receipt['limits'].endswith(sha(raw))
    pairs=HERE/'surprise_pairs.json'
    assert receipt['sha256']==sha(pairs)
    gate=json.loads(pairs.read_text())
    assert gate['plan_sha256']==sha(GATE/'020.plan.json')
    stats=json.loads((HERE/'surprise_costs.json').read_text())
    boots=json.loads(raw.read_text())['boots']
    assert [b['seed'] for b in boots]==list(range(20951,20957))
    late_audit.octet,late_audit.upper=late_audit.prepare()
    logs={}
    mixed=[[[0]*7 for b in boots] for _ in range(3)]
    pooled=[[0]*257 for _ in NAMES]
    for j,b in enumerate(boots):
        lines=b['serial'].splitlines()
        assert len(lines)==66 and lines[0]=='OK' and lines[-1]=='PASS'
        it=iter(lines[1:-1])
        for n in (32,64):
            for law,(cnt,events,changes) in enumerate(expected(b['seed'],n)):
                head=list(map(int,next(it).split()))
                assert head==[n,law,112,*cnt,0,0]
                arms=[]
                for i,name in enumerate(NAMES):
                    row=list(map(int,next(it).split()))
                    assert len(row)==278 and row[0]==i and events[i]==row[17:21],(head[:2],name,events[i],row[17:21])
                    v=[(hi<<32)+lo for hi,lo in zip(row[1:17:2],row[2:17:2])]
                    paid=sum(v[:7])
                    v.extend([paid-v[4]-v[6],paid,paid+v[7]])
                    for k,value in enumerate(v[-3:]):
                        mixed[k][j][i]+=value
                    bins=row[21:]
                    assert sum(bins)==cnt[3]
                    pooled[i]=[a+b for a,b in zip(pooled[i],bins)]
                    arms.append((v,bins))
                key=f'20951-20956-{n}-{LAWS[law]}'
                logs.setdefault(key,[]).append((cnt,events,changes,arms))
        assert not list(it)
        print('Checked independent blocks, questions and transitions',b['seed'],flush=True)
    table=['# Surprise observation ledger','','FRAME: calibration','CARRIER: software_orbit',
           'REPRO: python3 -B surprise_audit.py','Research-Gate: diagnostic hidden observation trial 020','',
           'Guest ticks per stream. Each timing column uses the median of six boot means.',
           'Task includes setup, clock, delivery, service and finish. Total adds output checks',
           'and the terminal scan. Return adds the optional inverse to total. Columns round',
           'independently. P95 is the upper bucket edge for service per question, pooled',
           'across requests. Switch and catch-up counts cover all six boots. See the [report](SURPRISE.md).','',
           '## Equal mix with one fixed policy across all eight cells','',
           '| Method | Task | Total | Return | P95 |','|---|---:|---:|---:|---:|']
    for i,name in enumerate(NAMES):
        table.append('| '+name+' | '+' | '.join(f'{median(row[i] for row in batch)/896:,.1f}' for batch in mixed)+f' | {p95(pooled[i]):,} |')
    table.extend(['','| Boot | Best direct | Local / direct | Gap / direct |','|---|---|---:|---:|'])
    for j,v in enumerate(mixed[1]):
        d=min(v[:5])
        table.append(f'| {20951+j} | {NAMES[v.index(d)]} | {v[5]/d:.4f} | {v[6]/d:.4f} |')
    for batch in mixed:
        print('Gap / best fixed direct',median(v[-1]/min(v[:5]) for v in batch))
    # Contrast selection by visible size with hindsight about the hidden law.
    for separate_laws in (False,True):
        ratios=[]
        for j,batch in enumerate(mixed[1]):
            groups={}
            for key,st in stats.items():
                groups.setdefault(key if separate_laws else key.split('-')[2],[]).append(st['times'][j])
            best=sum(min(list(map(sum,zip(*group)))[:5]) for group in groups.values())
            ratios.append(batch[-1]/best)
        print('Gap / direct by', 'size and law' if separate_laws else 'size',median(ratios),ratios)
    for key,blocks in logs.items():
        cnt,events,changes,arms=zip(*blocks)
        st=stats[key]
        assert st['counts']==list(map(sum,zip(*cnt)))
        eligible,flips=map(sum,zip(*changes))
        print(key,eligible,flips)
        table.extend(['','## '+key[12:],'',f'Using the preceding layer changes the winning tag in {flips:,} of {eligible:,} post-zero minima.','',
                      '| Method | Setup | Clock | Delivery | Service | Output | Finish | Scan | Inverse | Task | Total | Return | P95 | Opens | Closes | Catch-ups |',
                      '|---|'+'---:|'*15])
        for i,name in enumerate(NAMES):
            info=st['ticks'][name]
            times=[median(col)/112 for col in zip(*(a[i][0] for a in arms))]
            assert times==[info[f] for f in FIELDS]
            tail=p95(list(map(sum,zip(*(a[i][1] for a in arms)))))
            op,cl,quiet,lag=map(sum,zip(*(e[i] for e in events)))
            assert [tail,op,cl,lag]==[info[f] for f in ('p95_upper','opens','closes','late')]
            table.append('| '+name+' | '+' | '.join(f'{t:,.1f}' for t in times)+f' | {tail:,} | {op:,} | {cl:,} | {lag:,} |')
        table.extend(['','| Boot | Direct | Two-way | Task ratio | Total ratio | Return ratio |','|---|---|---|---:|---:|---:|'])
        for j,a in enumerate(arms):
            ratios=[]
            for k in (-3,-2,-1):
                v=[b[0][k] for b in a]
                ratios.append(min(v[5:])/min(v[:5]))
                assert ratios[-1]==st[FIELDS[k]][j]
                if k==-2:
                    assert v==st['times'][j]
                    assert st['winner'][j]==NAMES[v.index(min(v))]
                    assert st['direct'][j]==NAMES[v.index(min(v[:5]))]
                    assert st['adaptive'][j]==NAMES[v.index(min(v[5:]),5)]
            table.append(f"| {20951+j} | {st['direct'][j]} | {st['adaptive'][j]} | "+' | '.join(f'{v:.4f}' for v in ratios)+' |')
        score=gate['rows'][key]
        med=median(st['total'])
        assert score['candidate']['value']==med and score['uncertainty']==max(abs(v-med) for v in st['total'])
        assert score['signal']==st['counts'][8]/st['counts'][7]
    return '\n'.join(table)+'\n'


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Use python3 -B surprise_audit.py')
    text=audit()
    path=HERE/'SURPRISE_TABLES.md'
    if sys.argv[1:]:
        with path.open('x') as out:
            out.write(text)
    else:
        assert text==path.read_text()
