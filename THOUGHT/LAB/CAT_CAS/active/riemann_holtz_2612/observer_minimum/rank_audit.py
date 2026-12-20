"""Recheck the rank experiment directly from saved guest output.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B rank_audit.py
Inputs and controls from RANK_PLAN.md. See RANK_TABLES.md for the result.
"""
from collections import defaultdict
from statistics import median
import json
import sys
import rank_guest as run

TABLE=run.HERE/'RANK_TABLES.md'


def stream_inverse(code,a):
    # Read the encoded binary fraction with a zero suffix.
    bits=[(v>>i)&1 for v in code for i in range(8)]
    q=int.from_bytes(code[:2],'little')%512
    it=iter(bits[9:])
    scale=2**31
    v=low=0
    high=scale
    for _ in range(31):
        v=2*v+next(it)
    def event(good,left):
        nonlocal v,low,high
        cut=low+(high-low)*good//left
        hit=v<cut
        if hit:
            high=cut
        else:
            low=cut
        while True:
            if high<=scale//2:
                off=0
            elif low>=scale//2:
                off=scale//2
            elif low>=scale//4 and high<=3*scale//4:
                off=scale//4
            else:
                return hit
            v=(v-off)*2+next(it,0)
            low,high=2*(low-off),2*(high-off)
            assert low<=v<high
    budget=[2048-a+440-q,a]
    for left in range(440,0,-1):
        sign=event(q,left)
        m=q if sign else left-q
        gap=0
        while not event(m,budget[sign]-gap):
            gap+=1
        budget[sign]-=gap+1
        yield -1-gap if sign else gap
        q-=sign


def verify_inputs(seed,kind):
    values=[]
    for hist,walks in run.fixtures(seed,kind):
        prefix=[0]
        for x in hist*2:
            prefix.append(prefix[-1]+x)
        def count(p):
            return prefix[p%1024+512]-prefix[p%1024]
        for flip in (0,512):
            vec=[]
            for i in range(220):
                vec.extend((count(flip+i+1)-count(flip+i),count(flip-i-1)-count(flip-i)))
            a=count(flip)
            assert tuple(stream_inverse(run.stream_code(vec,a),a))==tuple(vec)
        for walk in walks:
            p=0
            values.append(count(p))
            for d in walk:
                p+=d
                values.append(count(p))
    return run.digest(values),len(values)


def audit():
    assert run.sha(run.RAW)=='4c3d570121a9656e2695ece09006af153b7be4a850e9d3bc8fda4c5f0ac9d1ff'
    data=json.loads(run.RAW.read_text())
    costs=json.loads(run.SUMMARY.read_text())
    pairs=json.loads(run.PAIRS.read_text())
    assert run.sha(run.PLAN)==pairs['plan_sha256']
    table=defaultdict(list)
    timed=0
    for boot in data['boots']:
        refs=[verify_inputs(boot['seed'],k) for k in range(4)]
        serial=boot['serial'].splitlines()
        assert serial[0]=='OK' and serial[-1]=='PASS'
        for line in serial[1:-1]:
            row=list(map(int,line.split()))
            if row[0]==99:
                continue
            k,aligned,rate=row[:3]
            assert row[-5:]==[refs[k][0],0,0,0,0]
            timed+=6*refs[k][1]
            for group,arm in enumerate(('stream','rank')):
                key='-'.join((arm,('pool','line')[aligned],run.KINDS[k]))
                cases=[]
                for j in range(3):
                    i=3+group*24+j*8
                    a,b,c,d,e,f,n,g=row[i:i+8]
                    t=a*2**32+b
                    setup=e*2**32+f
                    assert 0<setup<t and t>=rate*g*16
                    if j==2:
                        # 32 first-half lines plus 28 opposite lines, then
                        # every alternating-side access misses the two-line port.
                        assert n==2*(952 if group else 1832)
                        assert g==2*(60 if group else 940 if aligned else 115)
                    cases.append((t,setup,n,g))
                table[key,rate].append(cases)
    rows=['# Paired QEMU conversion and access costs','',
          'FRAME: calibration','CARRIER: software_orbit','REPRO: python3 -B rank_audit.py',
          'Research-Gate: diagnostic replay of trial 007','',
          'Each job covers one histogram. Batch and heavy jobs run 16 walks. Times are',
          'medians of six boot means, in guest ticks. Setup ends at the initial',
          'scan for direct methods or at completed encoding for the two codecs.',
          'Online time includes decoding. Separate medians need not add. Reads and',
          '16-word grants are means. Ratios use matched boot totals. Spread is',
          'maximum absolute deviation from the median against the faster control.','']
    for (key,rate),cases in sorted(table.items()):
        assert len(cases)==6
        obs=costs[key][str(rate)]
        ratios=[c[0]/min(a[0],b[0]) for a,b,c in cases]
        plain=[c[0]/a[0] for a,b,c in cases]
        center=median(ratios)
        spread=max(abs(v-center) for v in ratios)
        assert obs['ratio']==center and obs['margin']==spread and obs['vs_packed']==median(plain)
        assert min(plain)>1
        if rate:
            result=pairs['rows'][key]
            assert center==result['candidate']['value'] and spread==result['uncertainty']
        rows.extend([f'## {key} at {rate} ticks per word','',
                     f'Codec / packed {median(plain):.3f}. Codec / fastest control {center:.3f} +/- {spread:.3f}.','',
                     '| Method | Total | Setup | Online | Reads | Grants | Wins |',
                     '|---|---:|---:|---:|---:|---:|---:|'])
        for name,entries in zip(obs['arms'],zip(*cases),strict=True):
            t,s,n,g=zip(*entries)
            vals=[median(t)/2,median(s)/2,median(x-y for x,y in zip(t,s))/2,sum(n)/12,sum(g)/12,
                  sum(v[0]==min(u[0] for u in case) for v,case in zip(entries,cases))]
            assert vals==[obs['arms'][name][k] for k in ('ticks','setup','remaining','reads','grants','wins')]
            rows.append('| '+name+' | '+' | '.join(f'{x:,.2f}' for x in vals)+' |')
        rows.append('')
    assert len(table)==32
    print(timed,'timed outputs,',timed//2,'control outputs,',len(table)*3,'paced paired ratios')
    return '\n'.join(rows)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('assertions required')
    report=audit()
    if sys.argv[1:]==['--create']:
        with TABLE.open('x') as f:
            f.write(report)
    assert TABLE.read_text()==report
