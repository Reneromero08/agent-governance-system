"""Independent serial audit and hard deadline frontiers.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B deadline_audit.py
"""
from pathlib import Path
import json
import sys
from statistics import median
from bend_audit import sha

HERE=Path(__file__).resolve().parent
GATE=HERE.parents[3]/'_research/gates/observer-minimum'
NAMES='eager mask lazy checkpoint sticky local gap lag2 bytes'.split()
LAWS='sparse dense burst boundary stress'.split()
FIELDS='setup clock delivery service output finish scan inverse task total returned'.split()
METRICS=['ordinary','counted']
LIMITS=[2**i for i in range(9,24)]


def read():
    path=HERE/'deadline_boots.json'
    evidence=HERE/'deadline_pairs.json'
    result=json.loads((GATE/'021.result.json').read_text())
    assert result['limits'].endswith(sha(path)) and result['sha256']==sha(evidence)
    pairs=json.loads(evidence.read_text())
    assert pairs['plan_sha256']==sha(GATE/'021.plan.json')
    stats=json.loads((HERE/'deadline_costs.json').read_text())
    raw=json.loads(path.read_text())
    data={}
    for boot,b in enumerate(raw['boots']):
        assert b['seed']==22131+boot
        for m,metric in enumerate(METRICS):
            lines=iter(b[metric]['serial'].splitlines())
            assert next(lines)=='OK'
            for n in (32,64):
                for law,label in enumerate(LAWS):
                    key=f'22131-22136-{n}-{label}'
                    rec=stats[key][boot]
                    head=list(map(int,next(lines).split()))
                    assert head==[n,law,112,*rec['counts'],0,0]
                    for i,name in enumerate(NAMES):
                        r=list(map(int,next(lines).split()))
                        assert r[0]==i and len(r)==59
                        arm=rec['arms'][name]
                        log=data.setdefault((n,boot,law,name),{})
                        if not m:
                            a,c,d,s,o,f,h,v=[(u<<32)|w for u,w in zip(r[1:17:2],r[2:17:2])]
                            task=a+c+d+s+f
                            log['cost']=[a,c,d,s,o,f,h,v,task,task+o+h,task+o+h+v]
                            assert log['cost']==[arm[k] for k in FIELDS]
                        log[metric]=[]
                        for ctrl in range(2):
                            off=17+21*ctrl
                            hi,lo,job,t,kind,hits=r[off:off+6]
                            peak=hi*4294967296+lo
                            miss=r[off+6:off+21]
                            assert arm[metric][ctrl]==dict(peak=peak,job=job,t=t,kind=kind,miss=miss)
                            assert hits==head[6+2*ctrl]
                            log[metric].append((peak,miss,hits,(boot+22131,label,ctrl,job,t,kind)))
            assert list(lines)==['PASS']
    for n in (32,64):
        for law,label in enumerate(LAWS):
            rows=pairs['rows'][f'22131-22136-{n}-{label}']
            ratios=[]
            prices=[]
            for j in range(6):
                a=[data[n,j,law,name] for name in NAMES]
                measures=[(max(x[0] for x in r['counted']),r['cost'][9]) for r in a]
                direct=min(measures[:-1])
                ratios.append(measures[-1][0]/direct[0])
                prices.append(measures[-1][1]/direct[1])
            assert rows['candidate']['value']==median(ratios)
            assert rows['candidate']['costs']['relative_total']==median(prices)
            assert rows['uncertainty']==max(abs(x-median(ratios)) for x in ratios)
    return data


def frontier(peaks,prices):
    order=[]
    for limit in sorted(set(peaks.values())):
        feasible=[k for k,p in peaks.items() if p<=limit]
        best=min(feasible,key=prices.get)
        if not order or order[-1][1]!=best:
            order.append((limit,best))
    return order


def report(data):
    doc=['# Hard response budgets and timing ledger','','FRAME: calibration','CARRIER: software_orbit',
         'REPRO: python3 -B deadline_audit.py','Research-Gate: diagnostic deadlines in trial 021','',
         'See [methods and limits](DEADLINE.md). Zero misses required over primary and',
         'changed suffixes including stress. The cost objective uses four equally',
         'weighted hidden laws. Times are medians of six boot means, in guest ticks',
         'per stream. Columns round independently. Task includes setup, clock,',
         'delivery, service and finish. Total adds validation and scan.',
         'Return adds the optional inverse. Stress has its own totals.','']
    display={}
    for n in (32,64):
        prices={}
        view=display[n]={}
        doc.extend([f'## {n} sites',''])
        for title,laws in [('Equal mix',range(4)),('Stress only',[4])]:
            doc.extend(['### '+title,'','| Policy | Setup | Clock | Delivery | Service | Check | Finish | Scan | Inverse | Task | Total | Return |',
                        '|---|'+'---:|'*len(FIELDS)])
            for name in NAMES:
                rows=[[sum(data[n,j,law,name]['cost'][k] for law in laws)/(112*len(laws))
                       for k in range(len(FIELDS))] for j in range(6)]
                values=list(map(median,zip(*rows)))
                if len(laws)==4:
                    prices[name]=values[9]
                    view[name]=dict(cost=values[9],returned=values[10])
                doc.append('| '+name+' | '+' | '.join(f'{v:,.1f}' for v in values)+' |')
            doc.append('')
        for metric,title in zip(METRICS,['Elapsed ticks','Guest instructions']):
            peaks={}
            doc.extend(['### '+title,'',
                        '| Policy | Maximum | Seed | Law | Suffix changed | Job | Tick | Question |',
                        '|---|---:|---:|---|---|---:|---:|---|'])
            for name in NAMES:
                runs=[x for j in range(6) for law in range(5) for x in data[n,j,law,name][metric]]
                peak,_,_,witness=max(runs,key=lambda v:v[0])
                seed,label,ctrl,job,t,kind=witness
                q=['point','minimum','sum'][kind]
                doc.append(f"| {name} | {peak:,} | {seed} | {label} | {['no','yes'][ctrl]} | {job} | {t} | {q} |")
                peaks[name]=peak
                misses=list(map(sum,zip(*(x[1] for x in runs))))
                assert all((p>0)==(d<peak) for d,p in zip(LIMITS,misses))
                view[name][metric]=dict(peak=peak,miss=misses)
                hits=sum(x[2] for x in runs)
            edges=frontier(peaks,prices)
            print(n,title,hits,edges)
            doc.extend(['','| Minimum budget | Cheapest eligible policy | Total |','|---:|---|---:|'])
            for d,name in edges:
                doc.append(f'| {d:,} | {name} | {prices[name]:,.1f} |')
            doc.extend(['',f'Misses among {hits:,} replies. A reply exactly at the limit passes.','',
                        '| Budget | '+' | '.join(NAMES)+' |','|---:|'+'---:|'*len(NAMES)])
            for i,limit in enumerate(LIMITS):
                doc.append(f'| {limit:,} | '+' | '.join(f"{view[k][metric]['miss'][i]:,}" for k in NAMES)+' |')
            doc.extend(['','Maximum by seed, both suffixes and all five laws.','',
                        '| Policy | '+' | '.join(str(22131+j) for j in range(6))+' |','|---|'+'---:|'*6])
            for name in NAMES:
                vals=[max(x[0] for law in range(5) for x in data[n,j,law,name][metric]) for j in range(6)]
                doc.append('| '+name+' | '+' | '.join(f'{v:,}' for v in vals)+' |')
            doc.append('')
    return '\n'.join(doc),display


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Use python3 -B deadline_audit.py')
    text,display=report(read())
    html=(HERE/'deadline_template.html').read_text().replace('/*MEASUREMENTS*/',json.dumps(display))
    for file,body in [('DEADLINE_TABLES.md',text),('deadline.html',html)]:
        if sys.argv[1:]:
            with (HERE/file).open('x') as out:
                out.write(body)
        else:
            assert body==(HERE/file).read_text()
