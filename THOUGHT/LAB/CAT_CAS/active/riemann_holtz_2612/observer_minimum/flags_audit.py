"""Recover order-balanced costs and eligibility directly from the serial rows.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B flags_audit.py
"""
from pathlib import Path
from statistics import median
import json
import sys
from bend_audit import sha

HERE=Path(__file__).resolve().parent
GATE=HERE.parents[3]/'_research/gates/observer-minimum'
NAMES='oldloop-fixed oldloop-rotate oldcompiled-fixed oldcompiled-rotate loop-fixed loop-rotate compiled-fixed compiled-rotate'.split()
LAWS='sparse dense burst boundary stress'.split()
FIELDS='setup clock delivery service output finish scan inverse task total returned'.split()
AXES=('step','span','reply')


def read():
    raw=HERE/'flags_boots.json'
    pairs=HERE/'flags_pairs.json'
    result=json.loads((GATE/'025.result.json').read_text())
    assert result['limits'].endswith(sha(raw)) and result['sha256']==sha(pairs)
    gate=json.loads(pairs.read_text())
    assert gate['plan_sha256']==sha(GATE/'025.plan.json')
    stats=json.loads((HERE/'flags_costs.json').read_text())
    data={}
    for j,b in enumerate(json.loads(raw.read_text())['boots']):
        assert b['seed']==26981+j
        for i,name in enumerate(NAMES):
            runs=b[name.split('-')[0]]
            for law,label in enumerate(LAWS):
                rec=stats['26981-26986-64-'+label][j]
                arm=rec['arms'][name]
                log=data[j,law,name]=dict(times=[],normal=[],work=[])
                for order,key in [(0,'ordinary'),(1,'ordinary'),(0,'counted')]:
                    lines=runs[order][key]['serial'].splitlines()
                    assert lines[0]=='OK' and lines[-1]=='PASS'
                    head=list(map(int,lines[1+3*law].split()))
                    assert head==[64,law,112,*rec['counts'],0,0]
                    r=list(map(int,lines[2+3*law+i%2].split()))
                    assert r[0]==i%2 and len(r)==41
                    if key=='ordinary':
                        a,c,d,s,o,f,h,v=[u*4294967296+w for u,w in zip(r[1:17:2],r[2:17:2])]
                        task=a+c+d+s+f
                        row=[a,c,d,s,o,f,h,v,task,task+o+h,task+o+h+v]
                        assert row==[arm['runs'][order][k] for k in FIELDS]
                        log['times'].append(row)
                    for ctrl in (0,1):
                        obs=[]
                        for k,axis in enumerate(AXES):
                            off=17+12*ctrl+4*k
                            hi,lo,at,count=r[off:off+4]
                            x=hi*4294967296+lo
                            job,t=divmod(at,256)
                            hits=head[6+ctrl*2]
                            assert count==[44*112,hits+112,hits][k]
                            assert arm[key][2*order+ctrl][axis]==[x,job,t]
                            obs.append(x)
                        log['work' if key=='counted' else 'normal'].append(obs)
                log['mean']=[sum(v)/2 for v in zip(*log['times'])]
                assert log['mean']==[arm[k] for k in FIELDS]
    assert len(data)==240
    peaks={}
    for name in NAMES:
        peaks[name]={}
        for kind in ('normal','work'):
            results=[p for j in range(6) for law in range(5) for p in data[j,law,name][kind]]
            peaks[name][kind]=list(map(max,zip(*results)))
    ok=[k for k in NAMES if peaks[k]['work'][1]<=7800 and peaks[k]['work'][2]<=5000]
    assert ok==NAMES[3:]
    for name in NAMES[4:]:
        old=peaks['old'+name]['work']
        assert [a-b for a,b in zip(old,peaks[name]['work'])]==[28,1176,0]
    for law,label in enumerate(LAWS):
        row=gate['rows']['26981-26986-64-'+label]
        ratios=[]
        choices=[]
        for j in range(6):
            fixed,rotating=[min((k for k in ok if k.endswith(suffix)),key=lambda k:data[j,law,k]['mean'][9])
                            for suffix in ('fixed','rotate')]
            ratios.append(data[j,law,rotating]['mean'][9]/data[j,law,fixed]['mean'][9])
            choices.append((fixed,rotating))
        assert row['valid'] and row['signal']==1 and row['noise']==0
        assert row['candidate']['value']==median(ratios) and row['baseline']['value']==1
        for i,side in enumerate(('baseline','candidate')):
            costs=row[side]['costs']
            assert [costs['interval'],costs['reply']]==[max(peaks[v[i]]['work'][k] for v in choices) for k in (1,2)]
        assert row['uncertainty']==max(abs(x-median(ratios)) for x in ratios)
    return data,peaks


def report(data,peaks):
    doc=['# Fixed and rotating vector schedules at 7,800 / 5,000','','FRAME: calibration',
         'CARRIER: software_orbit','REPRO: python3 -B flags_audit.py',
         'Research-Gate: diagnostic joint deadline test 025','',
         'See the [report](FLAGS.md) for methods. Peaks cover every seed, law and suffix.',
         'Each primary stream ran in both orders. Time columns average those two',
         'runs, divide by the stream count, then take the median across six seeds.',
         'The unit is guest ticks per stream. Task sums setup, clock, delivery,',
         'service and finish. Total adds output and scan. Return adds inverse.',
         'Columns round independently.','',
         '| Layout | Step instructions | Interval instructions | Reply instructions | Both limits | Peak interval ticks | Peak reply ticks |',
         '|---|---:|---:|---:|---|---:|---:|']
    for name in NAMES:
        a,b,c=peaks[name]['work']
        _,d,e=peaks[name]['normal']
        ok='yes' if b<=7800 and c<=5000 else 'no'
        doc.append(f'| {name} | {a:,} | {b:,} | {c:,} | {ok} | {d:,} | {e:,} |')
    for title,laws in [('Equal mix',range(4)),*[(label.title(),[i]) for i,label in enumerate(LAWS)],
                       ('Three later primary laws, diagnostic',range(1,4))]:
        doc.extend(['','## '+title,'','| Policy | Setup | Clock | Delivery | Service | Check | Finish | Scan | Inverse | Task | Total | Return |',
                    '|---|'+'---:|'*len(FIELDS)])
        timed={}
        for name in NAMES:
            timed[name]=[[sum(data[j,law,name]['mean'][k] for law in laws)/(112*len(laws))
                          for k in range(len(FIELDS))] for j in range(6)]
            values=list(map(median,zip(*timed[name])))
            doc.append('| '+name+' | '+' | '.join(f'{v:,.1f}' for v in values)+' |')
        doc.extend(['','Ratios use the new arithmetic on both sides, rotating divided by fixed.',
                    'Each ratio compares identical schedules.','',
                    '| Seed | Loop total | Loop with inverse | Compiled total | Compiled with inverse |',
                    '|---:|---:|---:|---:|---:|'])
        ratios=[]
        for j in range(6):
            row=[timed[f+'-rotate'][j][k]/timed[f+'-fixed'][j][k]
                 for f in ('loop','compiled') for k in (9,10)]
            ratios.append(row)
            doc.append('| '+str(26981+j)+' | '+' | '.join(f'{v:.5f}' for v in row)+' |')
        doc.append('| Paired median | '+' | '.join(f'{median(v):.5f}' for v in zip(*ratios))+' |')
    return '\n'.join(doc)+'\n'


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Use python3 -B flags_audit.py')
    text=report(*read())
    if sys.argv[1:]:
        with (HERE/'FLAGS_TABLES.md').open('x') as out:
            out.write(text)
    else:
        assert (HERE/'FLAGS_TABLES.md').read_text()==text
