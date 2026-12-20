"""Independent reduction of the 64-site serial evidence and lane map.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B joint_audit.py
"""
from pathlib import Path
from statistics import median
import json
import sys
from bend_audit import sha
from joint_lanes import check

HERE=Path(__file__).resolve().parent
GATE=HERE.parents[3]/'_research/gates/observer-minimum'
NAMES='eager mask lazy checkpoint sticky local gap lag2 bytes fused anchor fixed rotate'.split()
LAWS='sparse dense burst boundary stress'.split()
FIELDS='setup clock delivery service output finish scan inverse task total returned'.split()
METRICS=('ordinary','counted')
AXES=('step','span','reply')


def read():
    path=HERE/'joint_boots.json'
    evidence=HERE/'joint_pairs.json'
    result=json.loads((GATE/'023.result.json').read_text())
    assert result['limits'].endswith(sha(path)) and result['sha256']==sha(evidence)
    pairs=json.loads(evidence.read_text())
    assert pairs['plan_sha256']==sha(GATE/'023.plan.json')
    stats=json.loads((HERE/'joint_costs.json').read_text())
    raw=json.loads(path.read_text())
    data={}
    for j,b in enumerate(raw['boots']):
        assert b['seed']==24541+j
        for variant,names in [('scalar',NAMES[:11]),('vector',NAMES[11:])]:
            for metric in METRICS:
                lines=b[variant][metric]['serial'].splitlines()
                assert lines[0]=='OK' and lines[-1]=='PASS'
                lines=lines[1:-1]
                width=len(names)+1
                for offset in range(0,len(lines),width):
                    head=list(map(int,lines[offset].split()))
                    if head[0]!=64:
                        assert variant=='scalar' and head[0]==32
                        continue
                    law=head[1]
                    rec=stats['24541-24546-64-'+LAWS[law]][j]
                    assert head==[64,law,112,*rec['counts'],0,0]
                    for i,name in enumerate(names):
                        r=list(map(int,lines[offset+1+i].split()))
                        assert r[0]==i and len(r)==41
                        arm=rec['arms'][name]
                        log=data.setdefault((j,law,name),{})
                        if metric=='ordinary':
                            a,c,d,s,o,f,h,v=[u*4294967296+w for u,w in zip(r[1:17:2],r[2:17:2])]
                            task=a+c+d+s+f
                            log['cost']=[a,c,d,s,o,f,h,v,task,task+o+h,task+o+h+v]
                            assert log['cost']==[arm[k] for k in FIELDS]
                        for ctrl in (0,1):
                            for k,axis in enumerate(AXES):
                                off=17+12*ctrl+4*k
                                hi,lo,at,count=r[off:off+4]
                                x=hi*4294967296+lo
                                job,t=divmod(at,256)
                                hits=head[6+ctrl*2]
                                assert count==[44*112,hits+112,hits][k]
                                assert arm[metric][ctrl][axis]==[x,job,t]
                                log.setdefault((metric,axis),[]).append(x)
    assert len(data)==6*5*13
    peaks={}
    for name in NAMES:
        peaks[name]={}
        for m in METRICS:
            peaks[name][m]=[max(max(data[j,k,name][m,a]) for j in range(6) for k in range(5)) for a in AXES]
    eligible=[k for k in NAMES if peaks[k]['counted'][1]<=10000 and peaks[k]['counted'][2]<=5000]
    assert eligible==['fixed','rotate']
    for law,label in enumerate(LAWS):
        row=pairs['rows']['24541-24546-64-'+label]
        ratios=[data[j,law,'rotate']['cost'][9]/data[j,law,'fixed']['cost'][9] for j in range(6)]
        assert row['valid'] and row['signal']==1 and row['noise']==0
        assert row['candidate']['value']==median(ratios) and row['baseline']['value']==1
        for k,name in [('baseline','fixed'),('candidate','rotate')]:
            costs=row[k]['costs']
            assert [costs['interval'],costs['reply']]==peaks[name]['counted'][1:]
        assert row['uncertainty']==max(abs(x-median(ratios)) for x in ratios)
    return data,peaks


def report(data,peaks):
    doc=['# Joint feasibility and cost ledger','','FRAME: calibration','CARRIER: software_orbit',
         'REPRO: python3 -B joint_audit.py','Research-Gate: diagnostic 64-site trial 023','',
         'See the [report](JOINT.md) for timing boundaries. Every peak includes both suffixes,',
         'all five laws and six seeds. Elapsed peaks and instruction counts are distinct.','',
         '| Layout | Step instructions | Interval instructions | Reply instructions | Both limits | Peak interval ticks | Peak reply ticks |',
         '|---|---:|---:|---:|---|---:|---:|']
    for name in NAMES:
        a,b,c=peaks[name]['counted']
        _,d,e=peaks[name]['ordinary']
        ok='yes' if b<=10000 and c<=5000 else 'no'
        doc.append(f'| {name} | {a:,} | {b:,} | {c:,} | {ok} | {d:,} | {e:,} |')
    doc.extend(['','Guest ticks per stream. Median across six boot means. Task charges setup,',
                'clock, delivery, service and finish. Total adds output checks and terminal',
                'scan. Return adds the optional inverse. Columns round independently.'])
    for title,laws in [('Equal mix',range(4)),*[(label.title(),[i]) for i,label in enumerate(LAWS)]]:
        doc.extend(['','## '+title,'','| Policy | Setup | Clock | Delivery | Service | Check | Finish | Scan | Inverse | Task | Total | Return |',
                    '|---|'+'---:|'*len(FIELDS)])
        timed={}
        for name in NAMES:
            timed[name]=[[sum(data[j,law,name]['cost'][k] for law in laws)/(112*len(laws))
                          for k in range(len(FIELDS))] for j in range(6)]
            values=list(map(median,zip(*timed[name])))
            doc.append('| '+name+' | '+' | '.join(f'{v:,.1f}' for v in values)+' |')
        doc.extend(['','| Seed | Fixed total | Rotating total | Clock ratio | Reply ratio | Total ratio | With inverse ratio |',
                    '|---:|---:|---:|---:|---:|---:|---:|'])
        for j,(f,r) in enumerate(zip(timed['fixed'],timed['rotate'])):
            doc.append(f'| {24541+j} | {f[9]:,.1f} | {r[9]:,.1f} | '+' | '.join(f'{r[k]/f[k]:.5f}' for k in (1,3,9,10))+' |')
    return '\n'.join(doc)+'\n'


def maps():
    fixed=[(k%8)*8+k//8 for k in range(64)]
    rotating=check()
    # Compute the same permutation from the names of the address bits.
    axes=[2,1,0,3,4,5]
    for r,m in enumerate(rotating):
        expected=[sum(((k>>a)&1)<<(5-i) for i,a in enumerate(axes)) for k in range(64)]
        assert m==expected
        chosen=axes.index(r)
        assert chosen<3
        axes[chosen]=axes[3]
        axes=axes[:3]+axes[4:]+[r]
    assert axes==[2,1,0,3,4,5]
    return [fixed,rotating]


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Use python3 -B joint_audit.py')
    text=report(*read())
    html=(HERE/'joint_template.html').read_text().replace('/*MAPS*/',json.dumps(maps()))
    for file,body in [('JOINT_TABLES.md',text),('joint.html',html)]:
        if sys.argv[1:]:
            with (HERE/file).open('x') as out:
                out.write(body)
        else:
            assert body==(HERE/file).read_text()
