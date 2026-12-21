"""Verify one-source classification, checked streams and costs.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B source.py --verify
"""
import json
from hashlib import sha256
from statistics import median
import sys

from source_cases import FAMILIES,cases,header
from source_run import HERE,LAB,RAW,SEEDS,PLAN,RESULT,sha,sources
from source_audit import replay,check_model
from bend_audit import generator

LEDGER=HERE/'source_costs.json'
PAIRS=HERE/'source_pairs.json'
ARMS=('ascending','reverse','repeated','adaptive')


def verify(seed,serial,devices):
    lines=serial.splitlines()
    assert lines[0]=='OK' and lines[-1]=='PASS' and len(lines)==338
    rows=iter([list(map(int,s.split())) for s in lines[1:-1]])
    clock=generator(seed)
    erased={}
    panels=[]
    for d,(graph,bits) in enumerate(devices):
        runs={}
        for order in range(3):
            if order!=1:
                commands=[[next(clock)&3 for _ in range(64)] for _ in range(17)]
            for i in range(4):
                data=next(rows)
                mode=(seed+d+(3-i if order==1 else i))%4
                assert data[:3]==[d,order,mode] and len(data)==20+4*data[3] and data[7]==1105
                name=ARMS[mode]
                sig=data[3:7]+data[13:]
                if order==0:
                    transcript=[] if d in (24,27) else None
                    info,enc,records,witnesses=replay(graph,bits,mode,transcript)
                    assert sig==info+enc+records
                    if d==24:
                        erased[mode]=transcript
                    if d==27:
                        assert erased[mode]==transcript
                    if d==11:
                        assert witnesses and len(witnesses[0]['new']+witnesses[0]['test'])==7
                    if d==25:
                        assert info[:3]==[1,5461,30948]
                    if d==26:
                        assert info[0]==3
                    runs[name]=dict(signature=sig,reads=info[1],actions=info[2],
                                    stages=[records[j:j+4] for j in range(0,len(records),4)],
                                    witnesses=witnesses,timings=[])
                item=runs[name]
                assert item['signature']==sig
                table,out,size=check_model(graph,bits,data[13:20],data[3],d==27)
                errors=0
                for word in commands:
                    p=q=0
                    errors+=bits[p]!=out[q]
                    for a in word:
                        p=graph[p][a]
                        q=table[q][a]
                        errors+=bits[p]!=out[q]
                assert errors==data[8]==(136 if d==27 else 0)
                train,offline=[a*2**32+b for a,b in zip(data[9:13:2],data[10:13:2])]
                assert train>0 and offline>0
                item['timings'].append([train,offline])
        for arm in runs.values():
            arm['train'],arm['offline']=[sum(v)/2 for v in zip(*arm['timings'][:2])]
            arm['total']=arm['train']+arm['offline']
        panels.append(dict(seed=seed,index=d,size=size,needs_split=size>len(set(bits)),runs=runs))
    assert not list(rows)
    return panels


def score():
    raw=json.loads(RAW.read_text())
    assert raw['sources']==sources()
    assert [b['seed'] for b in raw['boots']]==list(SEEDS)
    panels=[]
    for b in raw['boots']:
        seed=b['seed']
        devices=list(cases(seed))
        assert sha256(header(devices).encode()).hexdigest()==b['fixtures']
        panels.extend(verify(seed,b['serial'],devices))
        print('Verified',seed,flush=True)
    caps=dict(dirty_bits=0,clean_bytes=max(b['clean'] for b in raw['boots']),
              readonly_bytes=max(b['ro'] for b in raw['boots']))
    summary={}
    rows={}
    for i,family in enumerate(FAMILIES):
        selected=[p for p in panels if p['index']//6==i]
        assert len(selected)==36
        pairs=summary[family]=[]
        for seed in SEEDS:
            group=[p for p in selected if p['seed']==seed]
            costs={name:{k:sum(p['runs'][name][k] for p in group) for k in
                         ('train','offline','total','reads','actions')} for name in ARMS}
            best=min(ARMS[:3],key=lambda name:costs[name]['total'])
            pairs.append(dict(seed=seed,costs=costs,best=best,
                              ratio=costs['adaptive']['total']/costs[best]['total']))
        ratios=[p['ratio'] for p in pairs]
        m=median(ratios)
        spread=max(abs(v-m) for v in ratios)
        rows['29321-29326-'+family]=dict(baseline=dict(value=1,costs=caps),candidate=dict(value=m,costs=caps),
            valid=True,uncertainty=spread,signal=sum(p['needs_split'] for p in selected)/36,noise=0)
        print(family,m,spread,[p['best'] for p in pairs])
        for name in (*ARMS,'best'):
            print(name,[round(sum(p['costs'][p['best'] if name=='best' else name][k] for p in pairs)/36,1)
                  for k in ('reads','actions','train','offline','total')])
    return dict(panels=panels,summary=summary),dict(plan_sha256=sha(PLAN),trials=['adaptive-order'],rows=rows)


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
                     replay='python3 -B '+str((HERE/'source.py').relative_to(LAB))+' --verify',
                     limits='At most seven reachable behaviors. Raw SHA256 '+sha(RAW)+' ledger SHA256 '+sha(LEDGER)))


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['--record'],['--verify']):
        raise SystemExit('Use python3 -B source.py --verify')
    main(sys.argv[1]=='--record')
