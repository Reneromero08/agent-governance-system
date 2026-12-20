"""Replay the matched comparisons and independently check access counts.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B adapt_audit.py
Inputs from ADAPT_PLAN.md and adapt_boots.json. See ADAPT_TABLES.md.
"""
from collections import defaultdict, OrderedDict
from pathlib import Path
from statistics import median
import json
import sys
import adapt_guest as run

TABLE=Path(__file__).with_name('ADAPT_TABLES.md')


def fills(xs):
    lru=OrderedDict()
    slots={}
    misses=reserved=0
    for x in xs:
        tag=x//16
        side=(x//256)%2
        if tag not in lru:
            lru[tag]=True
            misses+=1
            if len(lru)>2:
                lru.popitem(last=False)
        lru.move_to_end(tag)
        if slots.get(side)!=tag:
            reserved+=1
            slots[side]=tag
    return (len(xs),(len(xs)+15)//16,misses,reserved)


def schedule(h,steps):
    # Track only the identities of unavailable and extended entries.
    wide=set()
    missing=set()
    start=None
    def assign(edge,bits):
        nonlocal start
        wide.discard(edge)
        missing.discard(edge)
        if bits==2:
            missing.add(edge)
        elif bits==1:
            if start is None or edge<start:
                start=min(edge,148)
            elif edge>=start+72:
                start=edge-71
            evict=wide-set(range(start,start+72))
            wide.difference_update(evict)
            missing.update(evict)
            wide.add(edge)
    for i,x in enumerate(h[:512]):
        if i<220 or i>=292:
            assign(i if i<220 else i-512,(x>=15)+(x>=255))
    initial_missing=missing.copy()
    probes=[list(range(512)) for _ in range(4)]
    probes.append(list(reversed(range(224)))+list(range(224,512)))
    p=lo=hi=0
    last=None
    cache=[]
    hits=evictions=0
    prefix=[0]
    for v in h+h:
        prefix.append(prefix[-1]+v)
    outputs=[prefix[512]]
    for step in steps:
        new=p+step
        e=min(p,new)
        i=e%512
        x,y=h[i],h[i+512]
        z=abs(y-x)
        if e in cache:
            hits+=1
        elif z>7 or cache:
            cache.append(e)
            cache.sort()
            if len(cache)>5:
                cache.pop(0 if step>0 else -1)
                evictions+=1
            assert cache==list(range(cache[0],cache[-1]+1))
        fresh=new<lo or new>hi
        if fresh:
            for j,need in enumerate((x>=15,x>=(255 if -36<=e<36 else 15),
                                     e in missing,e in initial_missing)):
                if need:
                    probes[j].append(i)
                probes[j].append(i+512)
            probes[4].append(i+512)
        elif e!=last:
            for j,need in enumerate((z>7,z>(127 if -36<=e<36 else 7),
                                     e in missing,z==2048)):
                if need:
                    probes[j].extend((i,i+512))
        if fresh or (e!=last and e in missing):
            assign(e,(z>7)+(z>127))
        p=new
        lo,hi=min(lo,p),max(hi,p)
        last=e
        outputs.append(prefix[p%1024+512]-prefix[p%1024])
    assert len(probes[4])==512+hi-lo
    return outputs,[fills(v) for v in probes+[probes[4]]],hits,evictions


def check(seed,k):
    sig=2166136261
    totals=[[0]*4 for _ in range(6)]
    hits=evictions=0
    for h,steps in run.fixtures(seed,k):
        outputs,counts,a,b=schedule(h,steps)
        hits+=a
        evictions+=b
        sig=run.digest(outputs,sig)
        for j,c in enumerate(counts):
            totals[j]=[x+y for x,y in zip(totals[j],c)]
    assert run.oracle(seed,k)[-1][:2]==[hits,evictions]
    return sig,totals,hits,evictions


def expiry():
    # For each first crossing depth, the earliest possible crossing gives
    # the largest set still reachable. The two retired fields are outside it.
    for sign in (-1,1):
        for depth in range(220):
            p=sign*(depth+1)
            left=220-abs(p)
            slot=depth if sign>0 else 219-depth
            assert all(not p-left<=e<p+left for e in (2*slot-220,2*slot-219))
    for right in range(221):
        for left in range(221-right):
            assert set(range(right)).isdisjoint(range(220-left,220))


def audit():
    expiry()
    assert run.sha(run.RAW)=='ca980d7ad3f648a0e05f097e1671b65697d345f00e67c1ce4e21b450d3c3f826'
    data=json.loads(run.RAW.read_text())
    metrics=json.loads(run.SUMMARY.read_text())
    pairs=json.loads(run.PAIRS.read_text())
    assert pairs['plan_sha256']==run.sha(run.PLAN)
    assert json.loads(run.RESULT.read_text())['sha256']==run.sha(run.PAIRS)
    records=defaultdict(list)
    ports=defaultdict(list)
    events=defaultdict(list)
    for boot in data['boots']:
        seed=boot['seed']
        expected=[check(seed,k) for k in range(7)]
        for k,(_,_,hits,evicts) in enumerate(expected):
            events[run.KINDS[k]].append((hits,evicts))
        lines=boot['serial'].splitlines()
        assert len(lines)==44 and lines[0]=='OK' and lines[-1]=='PASS'
        for line in lines[1:-1]:
            fields=list(map(int,line.split()))
            k,l,rate=fields[:3]
            sig,totals,_,_=expected[k]
            assert fields[-7]==sig and fields[-4:]==[0]*4
            block=[]
            for arm in range(6):
                j=3+8*arm
                t,w,s=(fields[j+x]*2**32+fields[j+x+1] for x in (0,2,4))
                n,g=fields[j+6:j+8]
                assert [n,g]==[totals[arm][0],totals[arm][l+1]]
                assert 0<s<t and 0<=w<t and (rate or not w) and t>=rate*16*g
                block.append((t,s,t-s,n,g,w/t))
            key='10091-10096-'+run.PORTS[l]+'-'+run.KINDS[k]
            records[key,rate].append(block)
            if rate:
                ports[run.KINDS[k],seed].append(block)
    assert len(records)==42
    doc=['# Adaptive boundary timing and placement checks','',
         'FRAME: calibration','CARRIER: software_orbit','REPRO: python3 -B adapt_audit.py',
         'Research-Gate: diagnostic replay of closed trial 009','',
         'Setup, online and total guest ticks are separate medians of six boot',
         'means. Each boot uses ten panels per workload. The three timing columns',
         'need not add. Reads and grants average 60 panels. Wait is the median',
         'fraction of total ticks spent waiting. Wins count fastest aggregates',
         'among six methods. Ratios below one favor the adaptive stack.','',
         '## Placement and port sensitivity','',
         'Hits and evictions per 220-step job come from the host model. The final',
         'column lets each side use its fastest measured port within each boot.',
         'This descriptive ratio uses hindsight. The packed side may also pick',
         'its fastest of four methods.','',
         '| Walk | Hits | Evictions | Best-port ratio |','|---|---:|---:|---:|']
    for name,ev in events.items():
        hits,evicts=zip(*ev)
        r=[]
        for seed in run.SEEDS:
            bs=ports[name,seed]
            assert len(bs)==3
            r.append(min(b[5][0] for b in bs)/min(a[0] for b in bs for a in b[:4]))
        row=f'| {name} | {sum(hits)/60:.2f} | {sum(evicts)/60:.2f} | {median(r):.4f} |'
        print(row)
        doc.append(row)
    doc.append('')
    for rate in (4096,0):
        passed=[]
        wins=[0]*3
        for key in json.loads(run.PLAN.read_text())['holdouts']:
            bs=records[key,rate]
            assert len(bs)==6
            obs=metrics[key][str(rate)]
            ratios=[]
            for j,(label,arms) in enumerate((('ratios',range(4)),('adaptive',(2,3)),('static',(4,)))):
                xs=[b[5][0]/min(b[i][0] for i in arms) for b in bs]
                wins[j]+=sum(x<1 for x in xs)
                assert obs[label]==xs
                ratios.append(median(xs))
            med,adaptive,old=ratios
            spread=max(abs(x-med) for x in obs['ratios'])
            if med+spread<=.95:
                passed.append(key)
            if rate:
                pair=pairs['rows'][key]
                assert pair['candidate']['value']==med and pair['uncertainty']==spread
                assert pair['valid'] and pair['signal']==1 and pair['noise']==0
            doc.extend([f'## {key[12:]} at {rate} ticks per word','',
                        f'Adaptive stacks / best packed {med:.4f} +/- {spread:.4f}.',
                        f'Against adaptive packing only {adaptive:.4f}. Against original stacks {old:.4f}.','',
                        '| Method | Total | Setup | Online | Reads | Grants | Wait | Wins |',
                        '|---|---:|---:|---:|---:|---:|---:|---:|'])
            for j,name in enumerate(run.NAMES):
                t,s,o,n,g,w=zip(*(b[j] for b in bs))
                v=[median(t)/10,median(s)/10,median(o)/10,sum(n)/60,sum(g)/60,median(w),
                   sum(b[j][0]==min(a[0] for a in b) for b in bs)]
                assert v==[obs['arms'][name][k] for k in ('ticks','setup','online','reads','grants','wait_fraction','wins')]
                doc.append('| '+name+' | '+' | '.join(f'{x:,.3f}' for x in v)+' |')
            doc.append('')
        print(rate,'wins vs best packed, adaptive packed, old stacks',wins,'of 126. Margins',passed)
    return '\n'.join(doc)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('assertions required')
    text=audit()
    if sys.argv[1:]==['--create']:
        with TABLE.open('x') as f:
            f.write(text)
    assert TABLE.read_text()==text
