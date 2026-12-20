"""Independent arithmetic, output-trace and paired timing check.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fuse_audit.py
See FUSE_PLAN.md, fuse_boots.json and FUSE_TABLES.md.
"""
import json
from math import prod
from pathlib import Path
from statistics import median
import sys
import fuse

TABLE=Path(__file__).with_name('FUSE_TABLES.md')


def collapse(x):
    layer=[((x>>i)&1)*((x>>(8+i))&1) for i in range(8)]
    result=sum(v<<i for i,v in enumerate(layer))
    for places in ((8,10,12,14),(9,13),(11,)):
        layer=[prod(layer[i:i+2]) for i in range(0,len(layer),2)]
        result+=sum(v<<i for i,v in zip(places,layer,strict=True))
    return result


def signature(seed,n,c,d,jobs,trees):
    x=seed+n*17+c*89+d*127
    acc=2166136261
    modulus=2**32
    def generator():
        nonlocal x
        while True:
            x^=(x*8192)%modulus
            x^=x//131072
            x^=(x*32)%modulus
            yield x%65536
    words=generator()
    for _ in range(jobs):
        last=0
        for _ in range(n):
            w=next(words)
            if d:
                w|=next(words)|next(words)
            last=trees[w^(last*c)]
            acc=((acc^last)*16777619)%modulus
        next(words)
    return acc


def audit():
    assert fuse.sha(fuse.RAW)=='97f8335320229a487a691a4c395c2eb0e3dc188abdaebe1461acd81c4f83118f'
    data=json.loads(fuse.RAW.read_text())
    pairs=json.loads(fuse.PAIRS.read_text())
    metrics=json.loads(fuse.SUMMARY.read_text())
    assert pairs['plan_sha256']==fuse.sha(fuse.PLAN)
    assert json.loads(fuse.RESULT.read_text())['sha256']==fuse.sha(fuse.PAIRS)
    trees=[collapse(i) for i in range(65536)]
    assert trees==fuse.TREE
    lost=changed=wrong=0
    for w in range(65536):
        a,b=w%256,w//256
        product=a&b
        lost+=256*bool(product)
        wrong+=256*bool(a)
        changed+=256-2*int(product%2==0)
        assert a-(a&(~b))==product
    cases={key:[] for key in json.loads(fuse.PLAN.read_text())['holdouts']}
    total=0
    for boot in data['boots']:
        for i,name in enumerate(fuse.NAMES):
            code=boot['machine'][name]['listing']
            accesses=[op for op in code if '0x200000' in op]
            assert len(accesses)==(0,0,0,16,32,32,8,32,8)[i]
            if i in (5,6):
                assert all(x.startswith('xor' if j%2==0 else 'mov')
                           for j,x in enumerate(accesses))
            if i in (7,8):
                assert sum(x.startswith('xadd') for x in code)==len(accesses)//4
                assert all(x.startswith('mov') for x in accesses)
            assert boot['stack'][name]+16<=224
        lines=boot['serial'].splitlines()
        assert lines[0]=='OK' and lines[-1]=='PASS' and len(lines)==11
        assert list(map(int,lines[1].split()))==[2**24,lost,wrong,changed,0]
        for row in lines[2:-1]:
            n,c,d,jobs,*rest=map(int,row.split())
            assert jobs=={64:128,4096:16}[n]
            assert rest[-4:]==[signature(boot['seed'],n,c,d,jobs,trees),0,0,0]
            label='10541-10546-%d-%s-%s'%(n,('independent','chain')[c],('uniform','dense')[d])
            cases[label].append([rest[i]*2**32+rest[i+1] for i in range(0,18,2)])
            total+=n*jobs*9
    doc=['# AND-tree elapsed ticks and controls','',
         'FRAME: calibration','CARRIER: catalytic_tape','REPRO: python3 -B fuse_audit.py',
         'Research-Gate: diagnostic replay of trial 010','',
         'Each time is the median of six boot means, including per-job costs.',
         'Ratios compare within boots before taking the median. Spread is',
         'maximum absolute deviation. Below one favors the shared implementation.',
         'The unrolled method uses an ordinary lookup loop for dependent chains.',
         'The independent control toggles and restores the byte beside a direct AND.',
         'Split uses separate addition and restoration at all levels.','']
    wins=adds=0
    for key,blocks in cases.items():
        assert len(blocks)==6
        n=int(key.split('-')[2])
        count=128 if n==64 else 16
        ratios=[min(b[5:])/min(b[:3]) for b in blocks]
        control=[b[7]/b[4] for b in blocks]
        assert metrics[key]['ratios']==ratios and metrics[key]['add_vs_split']==median(control)
        med=median(ratios)
        error=max(abs(x-med) for x in ratios)
        decision=pairs['rows'][key]
        assert decision['candidate']['value']==med and decision['uncertainty']==error
        assert decision['valid'] and decision['noise']==0 and decision['signal']==1
        wins+=sum(x<1 for x in ratios)
        adds+=sum(x<1 for x in control)
        doc.extend(['## '+key[12:],'',
                    f'Fastest shared / fastest direct {med:.4f} +/- {error:.4f}.',
                    f'Full XADD / split {median(control):.4f}.','',
                    '| Method | Ticks per job | Ticks per tree | Relative to direct | Fastest boots |',
                    '|---|---:|---:|---:|---:|'])
        for i,name in enumerate(fuse.NAMES):
            t=median(b[i] for b in blocks)/count
            r=median(b[i]/min(b[:3]) for b in blocks)
            w=sum(b[i]==min(b) for b in blocks)
            stat=metrics[key]['arms'][name]
            assert (t,t/n,r,w)==tuple(stat[x] for x in ('ticks','per_tree','vs_direct','wins'))
            doc.append(f'| {name} | {t:,.2f} | {t/n:.3f} | {r:.4f} | {w} |')
        doc.append('')
    print(total,'timed trees and as many controls,',wins,'shared wins,',adds,'XADD over split wins')
    return '\n'.join(doc)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('assertions required')
    report=audit()
    if sys.argv[1:]==['--create']:
        with TABLE.open('x') as f:
            f.write(report)
    assert TABLE.read_text()==report
