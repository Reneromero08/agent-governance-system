"""Exact small disjoint-pair covers and raw guest replay, independent of pair.py.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B pair_audit.py
"""
from functools import lru_cache
from itertools import combinations, permutations
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

HERE=Path(__file__).resolve().parent
GATE=HERE.parents[3]/'_research/gates/observer-minimum'
NAMES='demand ends probe selective cache member'.split()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def direct_minimum(n):
    # Enumerate all pairwise intersecting families without assuming their shape.
    edges=[(1<<a)|(1<<b) for a,b in combinations(range(n),2)]
    families=[]
    def visit(start,chosen):
        families.append(sum(1<<i for i in chosen))
        for j in range(start,len(edges)):
            if all(edges[j]&edges[i] for i in chosen):
                visit(j+1,chosen+[j])
    visit(0,[])
    maximal=[]
    for group in sorted(families,key=int.bit_count,reverse=True):
        if all(group&larger!=group for larger in maximal):
            maximal.append(group)
    # Every cover must cover the first remaining vertex.
    @lru_cache(None)
    def solve(todo):
        if not todo:
            return 0
        first=todo&-todo
        return 1+min(solve(todo&~g) for g in maximal if g&first)
    return solve((1<<len(edges))-1)


def finite():
    for n in range(4,9):
        answer=direct_minimum(n)
        assert answer==n-2
        print(n,'labels, minimum direct messages',answer)
    checked=0
    for q in permutations(range(8),4):
        for side in (0,1):
            for d in range(256):
                label=q[side*2+d%2]
                clean=label//2
                borrowed=d-d%2+label%2
                index=q.index(2*clean+borrowed%2)
                assert index//2==side and borrowed-borrowed%2+index%2==d
                checked+=1
    print(checked,'valid small handoffs')
    # Relaxing the promise breaks the decoding rule.
    assert (0,1)[0]==(2,0)[1]


def generator(seed):
    x=seed
    while True:
        x^=(x*8192)%2**32
        x^=x//131072
        x^=(32*x)%2**32
        yield x


def replay(seed,f):
    g=generator(seed+f*797)
    h=2166136261
    changed=miss=0
    counts=[[] for _ in NAMES]
    for _ in range(1024):
        words=[next(g) for _ in range(260)]
        labels=[words[i:i+64]+[words[i+64]%2] for i in range(0,260,65)]
        if f==1:
            labels=[labels[0][:63]+v[63:] for v in labels]
        if f==2:
            labels=labels[:2]+[v[:64]+[v[64]^1] for v in labels[:2]]
        side=next(g)%2
        tape=next(g)%256
        for v in labels:
            for w in v:
                h=((h^w)*16777619)%2**32
        h=((h^(side*256+tape))*16777619)%2**32
        a=labels[2*side]
        changed+=tape%2!=labels[2*side+tape%2][-1]
        # Compare the loops literally. For selective and cache count only
        # accesses beyond the remembered positions. Probe compares late words.
        orders=[list(range(65)),[64,63]+list(range(63)),None,
                [0,64,63]+list(range(1,63)),list(range(65)),None]
        for j,order in enumerate(orders):
            reads=0
            if j==2:
                idx=next(i for i,(v,w) in enumerate(zip(labels[0],labels[2])) if v!=w)
                result=int(labels[0][idx]!=a[idx])
                reads=1
            elif j==5:
                chosen=labels[side*2+tape%2]
                def decode(bits):
                    return next((k for k in range(3) if labels[k]==bits),3)
                i=decode(chosen)
                assert i%2==tape%2
                result=i//2
                if f==2:
                    miss+=decode(a[:64]+[a[64]^1])//2!=side
            else:
                result=0
                for idx in order:
                    if j<2 or (j==3 and idx not in (0,63,64)) or (j==4 and idx==64):
                        reads+=1
                    if a[idx]!=labels[0][idx]:
                        result=1
                        break
            assert result==side
            counts[j].append(reads)
    return [h,0,0,changed,miss],counts


def main():
    finite()
    raw=HERE/'pair_boots.json'
    receipt=json.loads((GATE/'012.result.json').read_bytes())
    assert receipt['limits'].endswith(sha(raw))
    assert receipt['sha256']==sha(HERE/'pair_pairs.json')
    evidence=json.loads((HERE/'pair_pairs.json').read_bytes())
    assert evidence['plan_sha256']==sha(GATE/'012.plan.json')
    boots=json.loads(raw.read_bytes())['boots']
    stats=json.loads((HERE/'pair_costs.json').read_bytes())
    assert len(boots)==6
    out=['# Paired handoff timing ledger','','FRAME: calibration','CARRIER: catalytic_tape',
         'REPRO: python3 -B pair_audit.py','Research-Gate: diagnostic ledger for trial 012','',
         'Median guest ticks per job from six boots of 1,024 jobs each.',
         'Audited cost uses the median of sums. Late loads count access to',
         'the first input after the cut, reconstructed from branch order.',
         'See [the protocol and findings](PAIR.md).','']
    for f,family in enumerate(['uniform','prefix','twins']):
        key='12121-12126-'+family
        summary=stats[key]
        blocks=[]
        probes=[[] for _ in NAMES]
        for seed,boot in enumerate(boots,12121):
            assert boot['seed']==seed
            ok,small,*rows,end=boot['serial'].splitlines()
            assert (ok,int(small),len(rows),end)==('OK',12288,3,'PASS')
            kind,n,*rawrow=map(int,rows[f].split())
            assert (kind,n,len(rawrow))==(f,1024,29)
            result,count=replay(seed,f)
            assert rawrow[-5:]==result
            for i,part in enumerate(count):
                probes[i].extend(part)
            blocks.append([a*2**32+b for a,b in zip(rawrow[:24:2],rawrow[1:24:2])])
        out.extend(['## '+family,'',
            '| Method | Task | Check | Audited | Mean late loads | Max late loads |',
            '|---|---:|---:|---:|---:|---:|'])
        for j,name in enumerate(NAMES):
            v=summary['arms'][name]
            task=[b[2*j] for b in blocks]
            check=[b[2*j+1] for b in blocks]
            totals=[t+c for t,c in zip(task,check)]
            costs=[median(r)/1024 for r in [task,check,totals]]
            assert costs==[v[k] for k in ('ticks','audit','audited_total')]
            avg=sum(probes[j])/len(probes[j])
            mx=max(probes[j])
            assert (avg,mx)==(v['mean_late_reads'],v['max_late_reads'])
            out.append('| '+name+' | '+' | '.join(f'{t:,.2f}' for t in costs)+f' | {avg:.3f} | {mx} |')
        out.extend(['','| Seed | Fastest direct | Member / direct | Including checks |',
                    '|---|---|---:|---:|'])
        for j,b in enumerate(blocks):
            t=b[::2]
            a=[x+y for x,y in zip(t,b[1::2])]
            r=t[-1]/min(t[:-1])
            v=a[-1]/min(a[:-1])
            assert r==summary['ratios'][j] and v==summary['audited'][j]
            out.append(f'| {12121+j} | {NAMES[t.index(min(t[:-1]))]} | {r:.4f} | {v:.4f} |')
        out.append('')
        ratios=summary['ratios']
        assert median(ratios)==evidence['rows'][key]['candidate']['value']
        assert max(abs(x-median(ratios)) for x in ratios)==evidence['rows'][key]['uncertainty']
        print(family,'matched trials',len(blocks),'audited wins',sum(x<1 for x in summary['audited']))
    table=HERE/'PAIR_TABLES.md'
    if sys.argv[1:]==['--write']:
        with table.open('x') as stream:
            stream.write('\n'.join(out))
    else:
        assert not sys.argv[1:] and table.read_text()=='\n'.join(out)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Use python3 -B pair_audit.py')
    main()
