"""Verify every score, work count and raw elapsed pair.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B edit.py --verify
"""
from hashlib import sha256
from statistics import median
import json
import sys
from bend_audit import generator
from edit_cases import cases,header,FAMILIES,ARMS,SEEDS
from edit_run import RAW,PLAN,RESULT,HERE,LAB,sources,sha
from edit_audit import oracle,counts,exhaustive

LEDGER=HERE/'edit_costs.json'
PAIRS=HERE/'edit_pairs.json'
FIELDS=('ticks','updates','lanes','cells','trim','diagonals','snake','fallback')


def verify(batch):
    seed=batch['seed']
    pairs=list(cases(seed))
    assert len(pairs)==90 and sha256(header(pairs).encode()).hexdigest()==batch['inputs']
    streams=[]
    for b in batch['builds']:
        lines=b['serial'].splitlines()
        assert lines[0]=='OK' and lines[-1]=='PASS' and len(lines)==90*24+2
        streams.append(iter([list(map(int,r.split())) for r in lines[1:-1]]))
    rng=generator(seed)
    for d,(a,b) in enumerate(pairs):
        truth=oracle(a,b)
        assert truth==oracle(a[::-1],b[::-1])==oracle(b,a)
        arms={}
        offset=next(rng)%8
        for order in range(3):
            x,y=(a,b) if order<2 else (a[::-1],b[::-1])
            for i in range(8):
                m=(offset+(7-i if order==1 else i))%8
                name=ARMS[m]
                pred,work=counts(x,y,m,truth)
                timed,metered=[next(it) for it in streams]
                assert timed[:4]==metered[:4]==[d,order,m,pred],(seed,d,order,m,pred,timed,metered)
                assert timed[6:]==[0]*7 and metered[6:]==work,(seed,d,order,m,metered,work)
                ticks=timed[4]*2**32+timed[5]
                assert ticks>0 and metered[4]*2**32+metered[5]>0
                if order==0:
                    arms[name]=dict(answer=pred,orders=[],**dict(zip(FIELDS[1:],work)))
                arms[name]['orders'].append(ticks)
        for item in arms.values():
            item['ticks']=sum(item['orders'][:2])/2
        yield dict(seed=seed,device=d,bytes=[len(a),len(b)],distance=truth,arms=arms)
    assert not any(list(it) for it in streams)


def score():
    print('Exhaustive binary host checks',exhaustive())
    raw=json.loads(RAW.read_text())
    assert raw['sources']==sources() and [p['seed'] for p in raw['batches']]==list(SEEDS)
    builds=[b for p in raw['batches'] for b in p['builds']]
    assert len(builds)==12 and len({b['solver'] for b in builds})==2
    assert all(len({p['builds'][i]['solver'] for p in raw['batches']})==1 for i in (0,1))
    caps=dict(dirty_bits=0,clean_bytes=max(b['clean'] for b in builds),readonly_bytes=max(b['ro'] for b in builds))
    assert caps['clean_bytes']<=256 and caps['readonly_bytes']<=61568
    panels=[]
    for batch in raw['batches']:
        panels.extend(verify(batch))
    groups=[list(cases(seed)) for seed in SEEDS]
    for idx in range(3):
        assert len({pair for v in groups for pair in v[16*idx:16*(idx+1)]})==96
    signals=[sum(p['arms']['broken']['answer']!=p['distance'] for p in panels
                 if p['seed']==seed and 64<=p['device']<80)/16 for seed in SEEDS]
    print('Intervention',signals)
    summary={}
    rows={}
    all_direct=0
    for idx,family in enumerate(FAMILIES):
        pairs=summary[family]=[]
        for seed in SEEDS:
            group=[p for p in panels if p['seed']==seed and p['device']//16==idx]
            assert len(group)==16
            totals={a:{k:sum(p['arms'][a][k] for p in group) for k in FIELDS} for a in ARMS}
            choice=min(ARMS[1:7],key=lambda a:totals[a]['ticks'])
            all_direct+=totals[choice]['ticks']
            ratio=totals['field']['ticks']/totals[choice]['ticks']
            pairs.append(dict(seed=seed,totals=totals,choice=choice,ratio=ratio))
        ratios=[p['ratio'] for p in pairs]
        m=median(ratios)
        spread=max(abs(v-m) for v in ratios)
        rows['33701-33706-'+family]=dict(baseline=dict(value=1,costs=caps),candidate=dict(value=m,costs=caps),
                                         valid=True,uncertainty=spread,signal=min(signals),noise=0)
        print(family,m,spread,[p['choice'] for p in pairs])
        for name in (*ARMS[:-1],'direct'):
            print(name,[round(sum(p['totals'][p['choice'] if name=='direct' else name][k]
                          for p in pairs)/96,2) for k in FIELDS])
    for name in ARMS[:-1]:
        print(name,[sum(p['arms'][name][k] for p in panels if p['device']<80) for k in FIELDS])
    print('Direct',all_direct)
    return dict(panels=panels,summary=summary),dict(plan_sha256=sha(PLAN),trials=['field'],rows=rows)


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
                     replay='python3 -B '+str((HERE/'edit.py').relative_to(LAB))+' --verify',
                     limits='Byte lines up to 64. Guest elapsed ticks. Raw SHA256 '+sha(RAW)+' ledger SHA256 '+sha(LEDGER)))


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['--record'],['--verify']):
        raise SystemExit('Use python3 -B edit.py --verify')
    main(sys.argv[1]=='--record')
