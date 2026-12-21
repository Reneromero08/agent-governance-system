"""Recover paired costs, compare sensor menus and enforce the matched gate.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B silence.py --verify
"""
from hashlib import sha256
from statistics import median
import json
import sys
from bend_audit import generator
from silence_cases import cases,header,FAMILIES,ARMS
from silence_run import RAW,PLAN,RESULT,HERE,LAB,SEEDS,sources,sha
from silence_audit import check_limits,verdict,audit

LEDGER=HERE/'silence_costs.json'
PAIRS=HERE/'silence_pairs.json'
FIELDS=('ticks','reads','steps','lamps','comparisons','fallback')
MENUS={'terminal':ARMS[:2],'path':ARMS[2:4],'comparison':ARMS[4:6],'direct':ARMS[:6]}


def verify(batch):
    seed=batch['seed']
    devices=list(cases(seed))
    assert sha256(header(devices).encode()).hexdigest()==batch['inputs']
    streams=[]
    for b in batch['builds']:
        lines=b['serial'].splitlines()
        assert lines[0]=='OK' and lines[-1]=='PASS' and len(lines)==49*27+2
        streams.append(iter([list(map(int,r.split())) for r in lines[1:-1]]))
    assert len(streams)==2 and batch['builds'][0]['solver']==batch['builds'][1]['solver']
    rng=generator(seed)
    for d,pair in enumerate(devices):
        offset=next(rng)%9
        depth,n=verdict(pair[0])
        assert (depth,n)==verdict(pair[1])
        assert (d<48)==(n<=7)
        assert (d<36)==(depth<0)
        if d==48:
            assert depth==7 and n==8
        expected={}
        arms={}
        for order in range(3):
            for i in range(9):
                m=(offset+(8-i if order==1 else i))%9
                name=ARMS[m]
                key=(order==2,m)
                if key not in expected:
                    expected[key]=audit(pair[order==2],m,depth)
                pred,work,fallback=expected[key]
                assert bool(pred)==(depth>=0 and m!=8 and (m==7 or d!=48))
                assert fallback==(24<=d<36 and m in (4,5,6))
                timed,metered=[next(it) for it in streams]
                assert timed[:4]==metered[:4]==[d,order,m,pred],(timed,metered,d,order,m,pred)
                assert timed[6:]==[0,0,0,0,2166136261] and metered[6:]==work,(d,order,m,metered,work)
                ticks=timed[4]*2**32+timed[5]
                assert ticks>0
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
    panels=[]
    for batch in raw['batches']:
        panels.extend(verify(batch))
        print('Verified',batch['seed'],flush=True)
    signal=min(sum(p['arms']['sham']['answer']==0 for p in panels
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
            ratio=totals['recent']['ticks']/totals[choice['direct']]['ticks']
            pairs.append(dict(seed=seed,totals=totals,choice=choice,ratio=ratio))
        ratios=[p['ratio'] for p in pairs]
        m=median(ratios)
        spread=max(abs(v-m) for v in ratios)
        rows['30701-30706-'+family]=dict(baseline=dict(value=1,costs=caps),candidate=dict(value=m,costs=caps),
                                         valid=True,uncertainty=spread,signal=signal,noise=0)
        print(family,m,spread,[p['choice']['direct'] for p in pairs])
        for name in (*ARMS,*MENUS):
            print(name,[round(sum(p['totals'][p['choice'].get(name,name)][k] for p in pairs)/72,2) for k in FIELDS])
    return dict(panels=panels,summary=summary),dict(plan_sha256=sha(PLAN),trials=['recent'],rows=rows)


def main(record):
    def save(path,value):
        doc=json.dumps(value,sort_keys=True,separators=(',',':'))+'\n' if path==LEDGER else json.dumps(value,indent=2)+'\n'
        if record:
            with path.open('x') as f:
                f.write(doc)
        else:
            assert path.read_text()==doc
    ledger,evidence=score()
    save(LEDGER,ledger)
    save(PAIRS,evidence)
    save(RESULT,dict(evidence=str(PAIRS.relative_to(LAB)),sha256=sha(PAIRS),
                     replay='python3 -B '+str((HERE/'silence.py').relative_to(LAB))+' --verify',
                     limits='Seven future behaviors. Raw SHA256 '+sha(RAW)+' ledger SHA256 '+sha(LEDGER)))


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['--record'],['--verify']):
        raise SystemExit('Use python3 -B silence.py --verify')
    main(sys.argv[1]=='--record')
