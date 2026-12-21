"""Verify the sensor transcript, offline learner, controls and time gate.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B discover.py --verify
"""
from hashlib import sha256
import json
from statistics import median
import sys

from discover_audit import audit,generator
from discover_run import HERE,LAB,SEEDS,RAW,PLAN,RESULT,sha,sources
from discover_cases import cases,header,FAMILIES,replay_compass

PAIRS=HERE/'discover_pairs.json'
LEDGER=HERE/'discover_costs.json'


def score():
    raw=json.loads(RAW.read_text())
    assert raw['sources']==sources()
    assert [b['seed'] for b in raw['boots']]==list(SEEDS)
    ledger=dict(compass=replay_compass(),panels=[],summary={})
    for b in raw['boots']:
        seed=b['seed']
        devices=list(cases(seed))
        assert sha256(header(devices).encode()).hexdigest()==b['fixtures']
        lines=b['serial'].splitlines()
        assert len(lines)==158 and lines[0]=='OK' and lines[-1]=='PASS'
        rows=[list(map(int,l.split())) for l in lines[1:-1]]
        rng=generator(seed)
        for d,device in enumerate(devices):
            group=rows[6*d:6*d+6]
            assert [v[:3] for v in group]==[[d,j,(seed+d+j+i)%2] for j in range(3) for i in range(2)]
            info=audit(device,group,rng,d==25)
            if d==25:
                assert {r['errors'] for r in info['runs']}=={153}
            elif d==24:
                assert info['classes']==2 and all(not r['splits'] for r in info['runs'])
            elif d<6:
                target=ledger['compass']['paths'][d]
                assert info['classes']==target[1]+1
                assert all(r['splits'][-1][2]==target[3][target[1]-1:] for r in info['runs'])
            elif 18<=d<24:
                assert info['classes']*2<=info['states']
            ledger['panels'].append(dict(seed=seed,device=d,**info))
        print('Audited',seed,flush=True)
    caps=dict(dirty_bits=0,clean_bytes=max(b['clean'] for b in raw['boots']),
              readonly_bytes=max(b['ro'] for b in raw['boots']))
    rows={}
    for i,family in enumerate(FAMILIES):
        panels=[p for p in ledger['panels'] if p['device']//6==i]
        assert len(panels)==36
        summary=ledger['summary'][family]=[]
        ratios=[]
        for seed in SEEDS:
            pair=[]
            for local in (0,1):
                runs=[r for p in panels if p['seed']==seed for r in p['runs']
                      if r['order']<2 and r['local']==local]
                assert len(runs)==12
                record={k:sum(r[k] for r in runs)/2 for k in ['reads','letters']}
                times=[sum(v)/2 for v in zip(*(r['ticks'] for r in runs))]
                record.update(train=times[0],compile=times[1],checked=times[2],total=sum(times))
                pair.append(record)
            ratios.append(pair[1]['total']/pair[0]['total'])
            summary.append(dict(seed=seed,global_split=pair[0],local=pair[1],ratio=ratios[-1]))
        m=median(ratios)
        spread=max(abs(v-m) for v in ratios)
        key='28111-28116-'+family
        rows[key]=dict(baseline=dict(value=1,costs=caps),candidate=dict(value=m,costs=caps),
                       valid=True,uncertainty=spread,signal=sum(p['collapsed'] for p in panels)/36,noise=0)
        print(key,m,spread)
        for arm in ['global_split','local']:
            print(arm,{k:sum(p[arm][k] for p in summary) for k in summary[0][arm]})
    return ledger,dict(plan_sha256=sha(PLAN),trials=['local-leaf'],rows=rows)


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
                     replay='python3 -B '+str((HERE/'discover.py').relative_to(LAB))+' --verify',
                     limits='Complete reset cover required. Raw SHA256 '+sha(RAW)+' ledger SHA256 '+sha(LEDGER)))


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['--record'],['--verify']):
        raise SystemExit('Use python3 -B discover.py --verify')
    main(sys.argv[1]=='--record')
