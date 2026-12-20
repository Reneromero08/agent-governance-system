"""Replay raw maxima, compute the joint frontier and check the anchor bound.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B dual_audit.py
"""
from pathlib import Path
from statistics import median
import json
import sys
from bend_audit import sha
from deadline import inputs
from evolve_audit import trajectory
import late_audit

HERE=Path(__file__).resolve().parent
GATE=HERE.parents[3]/'_research/gates/observer-minimum'
NAMES='eager mask lazy checkpoint sticky local gap lag2 bytes fused anchor'.split()
LAWS='sparse dense burst boundary stress'.split()
FIELDS='setup clock delivery service output finish scan inverse task total returned'.split()
METRICS=('ordinary','counted')
AXES=('step','span','reply')


def anchor(n,x):
    # Use independently enumerated full scores, without the guest's gate
    # table. Reconstruct the initial origin from the first-stage minima.
    _,base,_=late_audit.advance(x,n,0,None)
    lg=n.bit_length()-1
    largest=0
    spread=0
    for t,cost in enumerate(trajectory(x,n)):
        if t:
            if t%lg==1:
                base+=2*max(0,sample-n//2)
            base*=2
        assert min(cost)>=base and all((v-base)%2==0 for v in cost)
        largest=max(largest,(max(cost)-base)//2)
        if t%lg==0:
            sample=(min(cost[:2])-base)//2
            delta=(min(cost[:2])-min(cost))//2
            assert delta<=n//2
            spread=max(spread,delta)
    assert largest<16384
    return largest,spread


def read():
    path=HERE/'dual_boots.json'
    evidence=HERE/'dual_pairs.json'
    result=json.loads((GATE/'022.result.json').read_text())
    assert result['limits'].endswith(sha(path)) and result['sha256']==sha(evidence)
    pairs=json.loads(evidence.read_text())
    assert pairs['plan_sha256']==sha(GATE/'022.plan.json')
    stats=json.loads((HERE/'dual_costs.json').read_text())
    raw=json.loads(path.read_text())
    late_audit.octet,late_audit.upper=late_audit.prepare()
    data={}
    for j,b in enumerate(raw['boots']):
        seed=b['seed']
        assert seed==23311+j
        for n in (32,64):
            biggest,spread=zip(*(anchor(n,x) for x in inputs(seed,n)))
            print(seed,n,'largest half residual and first site excess',max(biggest),max(spread))
        for metric in METRICS:
            it=iter(b[metric]['serial'].splitlines())
            assert next(it)=='OK'
            for size in (0,1):
                for law,label in enumerate(LAWS):
                    head=list(map(int,next(it).split()))
                    n=head[0]
                    assert n==(32 if j%2==size else 64)
                    rec=stats[f'23311-23316-{n}-{label}'][j]
                    assert head==[n,law,112,*rec['counts'],0,0]
                    for i,name in enumerate(NAMES):
                        r=list(map(int,next(it).split()))
                        assert r[0]==i and len(r)==41
                        arm=rec['arms'][name]
                        log=data.setdefault((n,j,law,name),{})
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
                                assert count==[(37 if n==32 else 44)*112,hits+112,hits][k]
                                assert arm[metric][ctrl][axis]==[x,job,t]
                                log.setdefault((metric,axis),[]).append((x,(seed,label,ctrl,job,t)))
            assert list(it)==['PASS']
    for n in (32,64):
        for law,label in enumerate(LAWS):
            row=pairs['rows'][f'23311-23316-{n}-{label}']
            ratios=[]
            prices=[]
            for j in range(6):
                a=[data[n,j,law,name] for name in NAMES]
                feasible=[]
                for r in a:
                    if max(r['counted','reply'])[0]<=(2500 if n==32 else 4600):
                        feasible.append((max(r['counted','step'])[0],r['cost'][9]))
                assert max(a[-1]['counted','reply'])[0]<=(2500 if n==32 else 4600)
                direct=min(feasible[:-1])
                ratios.append(feasible[-1][0]/direct[0])
                prices.append(feasible[-1][1]/direct[1])
            assert row['valid'] and row['signal']==1 and row['noise']==0
            assert row['candidate']['value']==median(ratios)
            assert row['candidate']['costs']['relative_total']==median(prices)
            assert row['uncertainty']==max(abs(x-median(ratios)) for x in ratios)
    return data


def frontier(view,metric,axis):
    # A layout can win somewhere exactly when no cheaper layout fits
    # both of its peak budgets. Cross-check against all threshold pairs.
    order=sorted(NAMES,key=lambda k:view[k]['total'])
    peaks={k:(view[k][metric][axis],view[k][metric]['reply']) for k in order}
    wins=set()
    for x,_ in peaks.values():
        for _,y in peaks.values():
            wins.add(next((k for k,(a,b) in peaks.items() if a<=x and b<=y),None))
    for i,k in enumerate(order):
        a,b=peaks[k]
        cheaper=[h for h in order[:i] if peaks[h][0]<=a and peaks[h][1]<=b]
        assert bool(cheaper)==(k not in wins)
    return [k for k in order if k in wins]


def report(data):
    doc=['# Joint peak budgets and full costs','','FRAME: calibration','CARRIER: software_orbit',
         'REPRO: python3 -B dual_audit.py','Research-Gate: diagnostic observation budgets 022','',
         'See [report](DUAL.md) and [interactive map](dual.html). Every row uses one',
         'policy. Peaks cover primary and changed futures and all five laws.',
         'Timing columns are median guest ticks per stream over six boot means.',
         'Task adds setup, clock, delivery, service and finish. Total adds checks',
         'and scan. Return includes inverse. Rounding is independent.','']
    display={}
    for n in (32,64):
        view=display[n]={}
        doc.extend([f'## {n} sites',''])
        for title,laws in [('Four equally weighted laws',range(4)),('Stress only',[4])]:
            doc.extend(['### '+title,'','| Policy | Setup | Clock | Delivery | Service | Check | Finish | Scan | Inverse | Task | Total | Return |',
                        '|---|'+'---:|'*len(FIELDS)])
            for name in NAMES:
                rows=[[sum(data[n,j,law,name]['cost'][k] for law in laws)/(112*len(laws))
                       for k in range(len(FIELDS))] for j in range(6)]
                values=list(map(median,zip(*rows)))
                if len(laws)==4:
                    view[name]=dict(total=values[9],returned=values[10])
                doc.append('| '+name+' | '+' | '.join(f'{v:,.1f}' for v in values)+' |')
            doc.append('')
        for metric,title in zip(METRICS,['Elapsed ticks','Guest instructions']):
            doc.extend(['### '+title,'','| Policy | Step | Interval | Reply | Step witness | Interval witness | Reply witness |',
                        '|---|---:|---:|---:|---|---|---|'])
            for name in NAMES:
                d=view[name][metric]={}
                labels=[]
                for axis in AXES:
                    val,w=max((x for j in range(6) for law in range(5)
                               for x in data[n,j,law,name][metric,axis]),key=lambda z:z[0])
                    d[axis]=val
                    seed,label,ctrl,job,t=w
                    labels.append(f"{seed} {label} {['P','C'][ctrl]} {job}/{t}")
                doc.append('| '+name+' | '+' | '.join(f'{d[k]:,}' for k in AXES)+' | '+' | '.join(labels)+' |')
            doc.extend(['','Witness gives seed, law, primary (P) or changed suffix (C), job/tick.',
                        'The last tick number (36 or 43) denotes final catch-up.',''])
            for axis,label in [('step','Single advance'),('span','Cumulative interval')]:
                names=frontier(view,metric,axis)
                print(n,metric,axis,names)
                doc.extend([f'#### {label} and reply','',
                            'Read from the top. Pick the first row meeting both ceilings.',
                            'If none qualify the pair is infeasible for these methods.','',
                            '| Method | Required advance budget | Required reply budget | Total |','|---|---:|---:|---:|'])
                for k in names:
                    v=view[k]
                    doc.append(f"| {k} | {v[metric][axis]:,} | {v[metric]['reply']:,} | {v['total']:,.1f} |")
                doc.append('')
    return '\n'.join(doc),display


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Use python3 -B dual_audit.py')
    text,display=report(read())
    html=(HERE/'dual_template.html').read_text().replace('/*MEASUREMENTS*/',json.dumps(display))
    for file,body in [('DUAL_TABLES.md',text),('dual.html',html)]:
        if sys.argv[1:]:
            with (HERE/file).open('x') as out:
                out.write(body)
        else:
            assert body==(HERE/file).read_text()
