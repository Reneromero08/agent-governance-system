"""Recover paired costs, compare sensor menus and enforce the matched gate.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B future.py --verify
"""
from hashlib import sha256
from statistics import median
import json
import sys
from bend_audit import generator
from future_cases import cases,header,FAMILIES,ARMS
from future_run import RAW,PLAN,RESULT,HERE,LAB,SEEDS,sources,sha
from future_audit import check_limits,verdict,audit

LEDGER=HERE/'future_costs.json'
PAIRS=HERE/'future_pairs.json'
FIELDS=('ticks','reads','steps','lamps','comparisons','fallback')
MENUS={'terminal':ARMS[2:4],'comparison':ARMS[4:7],'direct':ARMS[2:7]}


def verify(batch):
    seed=batch['seed']
    devices=list(cases(seed))
    assert sha256(header(devices).encode()).hexdigest()==batch['inputs']
    streams=[]
    for b in batch['builds']:
        lines=b['serial'].splitlines()
        assert lines[0]=='OK' and lines[-1]=='PASS' and len(lines)==61*27+2
        streams.append(iter([list(map(int,r.split())) for r in lines[1:-1]]))
    assert len(streams)==2 and batch['builds'][0]['solver']==batch['builds'][1]['solver']
    rng=generator(seed)
    for d,pair in enumerate(devices):
        offset=next(rng)%9
        depth,n,ident=verdict(pair[0])
        assert (depth,n,ident)==verdict(pair[1])
        assert (d<60)==(n<=7)
        if d<36:
            assert depth<0 and ident==(d<12)
        if 36<=d<48:
            assert 1<=depth<=5
        if d==60:
            assert depth==6 and n==8
        expected={}
        arms={}
        for order in range(3):
            for i in range(9):
                m=(offset+(8-i if order==1 else i))%9
                name=ARMS[m]
                key=(order==2,m)
                if key not in expected:
                    expected[key]=audit(pair[order==2],m)
                pred,work,fallback=expected[key]
                truth=ident if m==0 else depth!=0 if m==1 else depth<0 or (d==60 and m!=8)
                assert pred==truth
                assert not fallback or m==6
                timed,metered=[next(it) for it in streams]
                assert timed[:4]==metered[:4]==[d,order,m,pred],(timed,metered,d,order,m,pred)
                assert timed[6:]==[0,0,0,0,2166136261] and metered[6:]==work,(d,order,m,metered,work)
                ticks=timed[4]*2**32+timed[5]
                assert ticks>0 and metered[4]*2**32+metered[5]>0
                if not order:
                    arms[name]=dict(answer=pred,orders=[],reads=work[0],steps=work[1],
                                    lamps=work[2],comparisons=work[3],fallback=int(fallback))
                arms[name]['orders'].append(ticks)
        for item in arms.values():
            item['ticks']=sum(item['orders'][:2])/2
        yield dict(seed=seed,device=d,physical=len(pair[0][0]),classes=n,depth=depth,arms=arms)
    assert not any(list(it) for it in streams)


def score():
    check_limits()
    raw=json.loads(RAW.read_text())
    assert raw['sources']==sources() and [p['seed'] for p in raw['batches']]==list(SEEDS)
    builds=[b for p in raw['batches'] for b in p['builds']]
    caps=dict(dirty_bits=0,clean_bytes=max(b['clean'] for b in builds),readonly_bytes=max(b['ro'] for b in builds))
    assert len(builds)==12 and len({b['solver'] for b in builds})==1
    assert caps['clean_bytes']<=256 and caps['readonly_bytes']<=61568
    assert all(b['seconds']>0 and b['serial'].endswith('PASS\n') for b in builds)
    panels=[]
    for batch in raw['batches']:
        panels.extend(verify(batch))
        print('Verified',batch['seed'],flush=True)
    signal=min(sum(p['arms']['present']['answer']==1 for p in panels
                   if p['seed']==seed and 36<=p['device']<48)/12 for seed in SEEDS)
    summary={}
    rows={}
    for idx,family in enumerate(FAMILIES):
        pairs=summary[family]=[]
        for seed in SEEDS:
            group=[p for p in panels if p['seed']==seed and p['device']//12==idx]
            assert len(group)==12
            totals={a:{k:sum(p['arms'][a][k] for p in group) for k in FIELDS} for a in ARMS}
            choice={m:min(arms,key=lambda a:totals[a]['ticks']) for m,arms in MENUS.items()}
            ratio=totals['diversity']['ticks']/totals[choice['direct']]['ticks']
            pairs.append(dict(seed=seed,totals=totals,choice=choice,ratio=ratio))
        ratios=[p['ratio'] for p in pairs]
        m=median(ratios)
        spread=max(abs(v-m) for v in ratios)
        rows['31991-31996-'+family]=dict(baseline=dict(value=1,costs=caps),candidate=dict(value=m,costs=caps),
                                         valid=True,uncertainty=spread,signal=signal,noise=0)
        print(family,m,spread,[p['choice']['direct'] for p in pairs])
        for name in (*ARMS,*MENUS):
            print(name,[round(sum(p['totals'][p['choice'].get(name,name)][k] for p in pairs)/72,2) for k in FIELDS])
    return dict(panels=panels,summary=summary),dict(plan_sha256=sha(PLAN),trials=['diversity'],rows=rows)


def main(record):
    def save(path,value):
        doc=json.dumps(value,sort_keys=True,separators=(',',':'))+'\n' if path==LEDGER else json.dumps(value,indent=2)+'\n'
        if record:
            with path.open('x') as f:
                f.write(doc)
        else:
            assert path.read_text()==doc
    ledger,evidence=score()
    # Descriptive checks only. No change to the frozen score or trial.
    rows=[p for p in ledger['panels'] if p['device']<60]
    assert len(rows)==360
    print('Wrong as future tests',[(a,sum(p['arms'][a]['answer']!=(p['depth']<0) for p in rows))
                                   for a in ('physical','present')])
    for subset in (None,0,1):
        rich=[p['arms'] for p in rows if p['device']//12==1 and
              subset in (None,p['arms']['closure']['fallback'])]
        print('Rich, fallback',subset,len(rich),'closure / diversity',
              sum(a['closure']['ticks'] for a in rich)/sum(a['diversity']['ticks'] for a in rich))
    direct=sum(r['totals'][r['choice']['direct']]['ticks'] for v in ledger['summary'].values() for r in v)
    print('Total ticks, best paired direct',direct)
    for a in ARMS:
        print(a,sum(p['arms'][a]['ticks'] for p in rows))
    save(LEDGER,ledger)
    save(PAIRS,evidence)
    save(RESULT,dict(evidence=str(PAIRS.relative_to(LAB)),sha256=sha(PAIRS),
                     replay='python3 -B '+str((HERE/'future.py').relative_to(LAB))+' --verify',
                     limits='Seven future behaviors. Raw SHA256 '+sha(RAW)+' ledger SHA256 '+sha(LEDGER)))


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['--record'],['--verify']):
        raise SystemExit('Use python3 -B future.py --verify')
    main(sys.argv[1]=='--record')
