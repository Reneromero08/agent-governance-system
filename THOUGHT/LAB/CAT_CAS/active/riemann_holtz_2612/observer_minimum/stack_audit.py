"""Audit saved guest output from the single-walk study, without launching QEMU.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B stack_audit.py
Inputs from STACK_PLAN.md and stack_boots.json. Rebuild STACK_TABLES.md.
"""
from collections import OrderedDict, defaultdict
import json
from pathlib import Path
from statistics import median
import sys

import stack_guest as run

TABLE=Path(__file__).with_name('STACK_TABLES.md')


def grants(xs,port):
    if not port:
        return (len(xs)+15)//16
    misses=0
    live=OrderedDict()
    for x in xs:
        tag=x//16
        key=tag if port==1 else (x%512)//256
        if live.get(key)!=tag:
            misses+=1
            live[key]=tag
        live.move_to_end(key)
        if len(live)>2:
            live.popitem(last=False)
    return misses


def check_paths(seed,kind):
    totals=[[0]*4 for _ in range(5)]
    sig=2166136261
    for h,walk in run.fixtures(seed,kind):
        prefix=[0]
        for x in h+h:
            prefix.append(prefix[-1]+x)
        p=lo=hi=0
        last=None
        rows=[list(range(512)) for _ in range(4)]
        rows.append(list(range(223,-1,-1))+list(range(224,512)))
        tags=[None]*12
        positions=[0]
        for d in walk:
            nxt=p+d
            e=min(p,nxt)
            i=e%512
            endpoints=[i,i+512]
            change=abs(h[i+512]-h[i])
            slot=(2*abs(e)+(0 if e>=0 else -1))%12
            if nxt>hi or nxt<lo:
                for a,cap in enumerate((15,15,(255 if -36<=e<36 else 15),15)):
                    rows[a].extend(endpoints if h[i]>=cap else [i+512])
                rows[4].append(i+512)
                if change>7:
                    tags[slot]=e
            elif change>7:
                rows[0].extend(endpoints)
                if last!=e:
                    rows[1].extend(endpoints)
                    if not -36<=e<36 or change>127:
                        rows[2].extend(endpoints)
                    if tags[slot]!=e:
                        rows[3].extend(endpoints)
                        tags[slot]=e
            lo,hi=min(lo,nxt),max(hi,nxt)
            last=e
            p=nxt
            positions.append(p%1024)
            assert len(rows[4])==512+hi-lo
        assert grants(rows[4],2)==32+(hi+15)//16+(15-lo)//16
        sig=run.digest((prefix[x+512]-prefix[x] for x in positions),sig)
        for j,trace in enumerate(rows):
            totals[j][0]+=len(trace)
            for l in range(3):
                totals[j][l+1]+=grants(trace,l)
    return sig,totals


def audit():
    assert run.sha(run.RAW)=='ebfd63721dda1dbeccfd0926a6e64b0875a900202f86d93ed3c58ef8c6e2ce15'
    data=json.loads(run.RAW.read_text())
    stats=json.loads(run.SUMMARY.read_text())
    pairs=json.loads(run.PAIRS.read_text())
    assert pairs['plan_sha256']==run.sha(run.PLAN)
    assert json.loads(run.RESULT.read_text())['sha256']==run.sha(run.PAIRS)
    rows=defaultdict(list)
    across=defaultdict(list)
    for b in data['boots']:
        checks=[check_paths(b['seed'],k) for k in range(5)]
        lines=b['serial'].splitlines()
        assert lines[0]=='OK' and lines[-1]=='PASS' and len(lines)==32
        for line in lines[1:-1]:
            fields=list(map(int,line.split()))
            k,l,r=fields[:3]
            sig,totals=checks[k]
            assert fields[-6]==sig and fields[-4:]==[0]*4
            block=[]
            for i in range(5):
                j=3+i*8
                t,w,s=(fields[j+x]*2**32+fields[j+x+1] for x in (0,2,4))
                n,g=fields[j+6:j+8]
                assert [n,g]==[totals[i][0],totals[i][l+1]]
                assert 0<s<t and 0<=w<t and t>=16*r*g and (not w or r)
                block.append((t,s,t-s,n,g,w/t))
            rows[run.PORTS[l]+'-'+run.KINDS[k],r].append(block)
            if r and k==4:
                across[b['seed']].append(block)
    assert len(rows)==30 and len(across)==6
    doc=['# Two-stack QEMU records by workload and source policy','',
         'FRAME: calibration','CARRIER: software_orbit','REPRO: python3 -B stack_audit.py',
         'Research-Gate: diagnostic independent replay of trial 008','',
         'Each timing column reports the median of six boot means over ten jobs.',
         'Phase medians need not add. Reads and grants are means over 60 jobs.',
         'Ratios divide stack time by the indicated comparator within each boot.',
         'Spread is the maximum absolute deviation from the median ratio against',
         'the fastest control. The wait column is median stalled time as a fraction',
         'of total ticks. Wins count the fastest job aggregate per boot.','']
    for rate in (0,4096):
        passed=[]
        wins=plain=0
        for key in json.loads(run.PLAN.read_text())['holdouts']:
            blocks=rows[key,rate]
            assert len(blocks)==6
            ratios=[b[4][0]/min(x[0] for x in b[:4]) for b in blocks]
            vs=[b[4][0]/b[0][0] for b in blocks]
            wins+=sum(x<1 for x in ratios)
            plain+=sum(x<1 for x in vs)
            med=median(ratios)
            spread=max(abs(x-med) for x in ratios)
            obs=stats[key][str(rate)]
            assert obs['ratios']==ratios and obs['packed_ratios']==vs
            if med+spread<=0.95:
                passed.append(key)
            if rate:
                record=pairs['rows'][key]
                assert record['candidate']['value']==med and record['uncertainty']==spread
            doc.extend([f'## {key} at {rate} ticks per word','',
                        f'Stacks / ordinary packed {median(vs):.4f}. Stacks / fastest control {med:.4f} +/- {spread:.4f}.','',
                        '| Method | Ticks | Setup | Online | Reads | Grants | Wait | Wins |',
                        '|---|---:|---:|---:|---:|---:|---:|---:|'])
            for j,name in enumerate(run.NAMES):
                t,s,o,n,g,w=zip(*(b[j] for b in blocks))
                values=[median(t)/10,median(s)/10,median(o)/10,sum(n)/60,sum(g)/60,median(w),
                        sum(b[j][0]==min(x[0] for x in b) for b in blocks)]
                assert values==[obs['arms'][name][k] for k in ('ticks','setup','online','reads','grants','wait_fraction','wins')]
                doc.append('| '+name+' | '+' | '.join(f'{x:,.3f}' for x in values)+' |')
            doc.append('')
        print(rate,'vs plain',plain,'vs fastest',wins,'of 90, margins',passed)
    cross=[min(b[-1][0] for b in runs)/min(a[0] for b in runs for a in b[:-1]) for runs in across.values()]
    print('band, best measured port per side',min(cross),median(cross),max(cross))
    return '\n'.join(doc)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('assertions required')
    text=audit()
    if sys.argv[1:]==['--create']:
        with TABLE.open('x') as f:
            f.write(text)
    assert TABLE.read_text()==text
