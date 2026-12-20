"""Exhaustive small states, independent flip-set reference, serial and timing audit.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B return_audit.py
"""
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median
import json
import sys
import bend
from bend_audit import exhaustive, generator, words, sha
from return_constants import inverse

HERE=Path(__file__).resolve().parent
GATE=HERE.parents[3]/'_research/gates/observer-minimum'
NAMES='tiled reduced fixed forward roundtrip compiled'.split()


def transition(a,b):
    def clip(v):
        return max(-1,min(1,v))
    return clip(a+b),clip(a-b)


def permute(q):
    d=list(q)
    for level in range(len(d).bit_length()-1):
        s=1<<level
        for j in range(len(d)):
            if not j&s:
                d[j],d[j+s]=transition(d[j],d[j+s])
    return d


def signatures(cost):
    return [(a>b)-(a<b) for a,b in zip(cost[::2],cost[1::2])]


def count_states():
    seen=set()
    for p in product((-1,0,1),repeat=2):
        z=transition(*p)
        assert transition(*z)==p
        seen.add(z)
    assert len(seen)==9
    images=set()
    for q in product((-1,0,1),repeat=8):
        z=permute(q)
        assert inverse(z)==list(q)
        images.add(tuple(z))
    assert len(images)==6561
    print('All 9 local states and 6561 ternary fields at eight sites invert')
    results=Counter()
    minima=Counter()
    fields=set()
    for x in range(65536):
        cost=bend.field(x,16)
        q=signatures(cost)
        assert inverse(q)==[2*((x>>j)&1)-1 for j in range(16)]
        fields.add(bytes(v+1 for v in q))
        a=min(cost)
        results[(cost.index(a),a)]+=1
        minima[tuple(min(u,v) for u,v in zip(cost[::2],cost[1::2]))]+=1
    assert len(fields)==65536
    print('16-site phase fields, minimum vectors, answers, largest answer class',
          len(fields),len(minima),len(results),max(results.values()))
    for x in (1,2):
        c=bend.field(x,16)
        print('word',x,'message and cost',c.index(min(c)),min(c),'field',signatures(c))


def replay(seed,n,f):
    stream=generator(seed+n*109+877*f)
    patterns=words(n)
    h=2166136261
    for job in range(512):
        if f:
            tag=next(stream)%(2*n)
            x=patterns[tag]
            if f==2:
                blocks=0
                while blocks.bit_count()<n//32:
                    blocks|=1<<(next(stream)%(n//8))
                x^=sum(255<<(i*8) for i in range(n//8) if (blocks>>i)&1)
            flips=set()
            while len(flips)<n//(8*f):
                flips.add(next(stream)%n)
            x^=sum(1<<j for j in flips)
        else:
            x=sum(next(stream)<<(32*i) for i in range(n//32))
        scores=[None]*(2*n)
        for k in range(8):
            base=key=0
            for j in range(n//8):
                mismatch=((x^patterns[2*k])>>(8*j))&255
                a,b=dist[mismatch],dist[255^mismatch]
                base+=min(a,b)
                key+=(0 if a<b else 1 if a==b else 2)*3**j
            for i,v in enumerate(top[n//8,key]):
                scores[16*(i//2)+2*k+i%2]=base+v
        original=[2*((x>>i)&1)-1 for i in range(n)]
        assert permute(original)==signatures(scores)
        best=min(scores)
        for v in (x%2**32,x//2**32,256*best+scores.index(best)):
            h=((h^v)*16777619)%2**32
    return [h,0,0,512,0,0]


def main():
    global dist,top
    dist,top=exhaustive()
    count_states()
    # Validate the complete restricted inverse against the prior octet table.
    arr=(HERE/'return_data.inc').read_text().split('{')[1].split('}')[0]
    back=list(map(int,arr.replace(',',' ').split()))
    assert len(back)==6561
    for x in range(256):
        key=sum((a+1)*3**i for i,a in enumerate(signatures(bend.field(x,8))))
        assert back[key]==x
    raw=HERE/'return_boots.json'
    receipt=json.loads((GATE/'015.result.json').read_bytes())
    assert receipt['limits'].endswith(sha(raw))
    assert receipt['sha256']==sha(HERE/'return_pairs.json')
    evidence=json.loads((HERE/'return_pairs.json').read_bytes())
    assert evidence['plan_sha256']==sha(GATE/'015.plan.json')
    boots=json.loads(raw.read_bytes())['boots']
    stats=json.loads((HERE/'return_costs.json').read_bytes())
    assert len(boots)==6
    out=['# Reversible decoder timing ledger','','FRAME: calibration','CARRIER: software_orbit',
         'REPRO: python3 -B return_audit.py','Research-Gate: diagnostic ledger for trial 015','',
         'Median guest ticks per job from six boots of 512 jobs each.',
         'Common checks cover output, guards and input. Internal checks inspect',
         'the restored state, or the terminal field for the forward diagnostic.',
         'Totals are medians of sums. Ratios use the fastest eligible arms',
         'per boot, excluding forward-only. See [report](RETURN.md).','']
    for cell in range(6):
        n=32 if cell<3 else 64
        f=cell%3
        family=['uniform','single','burst'][f]
        key=f'15361-15366-{n}-{family}'
        summary=stats[key]
        blocks=[]
        for seed,boot in enumerate(boots,15361):
            assert boot['seed']==seed
            ok,*rows,end=boot['serial'].splitlines()
            assert (ok,len(rows),end)==('OK',6,'PASS')
            length,kind,count,*r=map(int,rows[cell].split())
            assert (length,kind,count,len(r))==(n,f,512,42)
            assert r[-6:]==replay(seed,n,f)
            blocks.append([a*2**32+b for a,b in zip(r[:36:2],r[1:36:2])])
        out.extend([f'## {n} sites, {family}','','| Method | Job | Check | Job + check | Internal | All |',
                    '|---|---:|---:|---:|---:|---:|'])
        for j,name in enumerate(NAMES):
            v=summary['arms'][name]
            task=[b[3*j] for b in blocks]
            check=[b[3*j+1] for b in blocks]
            extra=[b[3*j+2] for b in blocks]
            costs=[median(a)/512 for a in [task,check,[t+c for t,c in zip(task,check)],extra,
                                          [t+c+e for t,c,e in zip(task,check,extra)]]]
            assert costs==[v[k] for k in ('ticks','audit','audited_total','internal_check','with_internal')]
            out.append('| '+name+' | '+' | '.join(f'{t:,.2f}' for t in costs)+' |')
        out.extend(['','| Seed | Direct | Round trip | Compiled | Best with checks | Best with all |',
                    '|---|---|---:|---:|---:|---:|'])
        for j,b in enumerate(blocks):
            t=b[::3]
            a=[x+y for x,y in zip(t,b[1::3])]
            both=[x+y for x,y in zip(a,b[2::3])]
            for arm,field in enumerate(('forward','full','compiled'),3):
                assert summary[field][j]==t[arm]/min(t[:3])
            for v,field in zip((t,a,both),('ratios','audited','all_checks')):
                assert min(v[4:])/min(v[:3])==summary[field][j]
            out.append(f"| {15361+j} | {NAMES[t.index(min(t[:3]))]} | {summary['full'][j]:.4f} | {summary['compiled'][j]:.4f} | {summary['audited'][j]:.4f} | {summary['all_checks'][j]:.4f} |")
        out.append('')
        ratios=summary['ratios']
        assert median(ratios)==evidence['rows'][key]['candidate']['value']
        assert max(abs(x-median(ratios)) for x in ratios)==evidence['rows'][key]['uncertainty']
        print(n,family,'full checks wins',sum(x<1 for x in summary['all_checks']))
    table=HERE/'RETURN_TABLES.md'
    if sys.argv[1:]==['--write']:
        with table.open('x') as stream:
            stream.write('\n'.join(out))
    else:
        assert not sys.argv[1:] and table.read_text()=='\n'.join(out)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Use python3 -B return_audit.py')
    main()
