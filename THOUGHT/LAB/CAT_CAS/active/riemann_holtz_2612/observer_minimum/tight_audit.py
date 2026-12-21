"""Recover order-balanced costs and eligibility directly from the serial rows.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B tight_audit.py
"""
from pathlib import Path
from statistics import median
import json
import sys
from bend_audit import sha

HERE=Path(__file__).resolve().parent
GATE=HERE.parents[3]/'_research/gates/observer-minimum'
NAMES='loop-fixed loop-rotate compiled-fixed compiled-rotate'.split()
LAWS='sparse dense burst boundary stress'.split()
FIELDS='setup clock delivery service output finish scan inverse task total returned'.split()
AXES=('step','span','reply')


def read():
    raw=HERE/'tight_boots.json'
    pairs=HERE/'tight_pairs.json'
    result=json.loads((GATE/'024.result.json').read_text())
    assert result['limits'].endswith(sha(raw)) and result['sha256']==sha(pairs)
    gate=json.loads(pairs.read_text())
    assert gate['plan_sha256']==sha(GATE/'024.plan.json')
    stats=json.loads((HERE/'tight_costs.json').read_text())
    data={}
    for j,b in enumerate(json.loads(raw.read_text())['boots']):
        assert b['seed']==25751+j
        for i,name in enumerate(NAMES):
            runs=b[name.split('-')[0]]
            for law,label in enumerate(LAWS):
                rec=stats['25751-25756-64-'+label][j]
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
    assert len(data)==120
    peaks={}
    for name in NAMES:
        peaks[name]={}
        for kind in ('normal','work'):
            results=[p for j in range(6) for law in range(5) for p in data[j,law,name][kind]]
            peaks[name][kind]=list(map(max,zip(*results)))
    ok=[k for k in NAMES if peaks[k]['work'][1]<=8500 and peaks[k]['work'][2]<=5000]
    assert ok==NAMES[1:]
    for law,label in enumerate(LAWS):
        row=gate['rows']['25751-25756-64-'+label]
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
    doc=['# Fixed and rotating vector schedules at 8,500 / 5,000','','FRAME: calibration',
         'CARRIER: software_orbit','REPRO: python3 -B tight_audit.py',
         'Research-Gate: diagnostic joint deadline test 024','',
         'See the [report](TIGHT.md) for methods. Peaks cover every seed, law and suffix.',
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
        ok='yes' if b<=8500 and c<=5000 else 'no'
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
        doc.extend(['','Both ratios divide the rotating total by the compiled fixed total.','',
                    '| Seed | Compiled fixed | Looped rotation | Compiled rotation | Loop ratio | Compiled ratio |',
                    '|---:|---:|---:|---:|---:|---:|'])
        ratios=[]
        for j,(f,r,c) in enumerate(zip(timed['compiled-fixed'],timed['loop-rotate'],timed['compiled-rotate'])):
            ratios.append((r[9]/f[9],c[9]/f[9]))
            doc.append(f'| {25751+j} | {f[9]:,.1f} | {r[9]:,.1f} | {c[9]:,.1f} | {r[9]/f[9]:.5f} | {c[9]/f[9]:.5f} |')
        p,q=map(median,zip(*ratios))
        doc.append(f'| Paired median | | | | {p:.5f} | {q:.5f} |')
    return '\n'.join(doc)+'\n'


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Use python3 -B tight_audit.py')
    text=report(*read())
    if sys.argv[1:]:
        with (HERE/'TIGHT_TABLES.md').open('x') as out:
            out.write(text)
    else:
        assert (HERE/'TIGHT_TABLES.md').read_text()==text
