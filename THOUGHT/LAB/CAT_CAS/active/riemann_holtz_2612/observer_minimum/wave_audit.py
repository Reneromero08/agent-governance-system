"""Independent continuous endpoint, exact finite map and serial timing audit.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B wave_audit.py
"""
from pathlib import Path
from statistics import median
from math import pi,sqrt
import json
import hashlib
import sys

HERE=Path(__file__).resolve().parent
GATE=HERE.parents[3]/'_research/gates/observer-minimum'
NAMES='lookup arithmetic walsh table orbit unrolled'.split()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def motion(x,n,clip=False):
    y=[(-1)**((x>>i)&1) for i in range(n)]
    m=n.bit_length()-1
    for t in range(m):
        out=[0]*n
        for j,value in enumerate(y):
            out[j//2]+=value
            out[(j+n)//2]+=value if j%2 else -value
        assert clip or sum(v*v for v in out)==n*(2**(t+1))
        y=[-1 if v<0 else 1 for v in out] if clip and t<m-1 else out
    return [v*(-1)**k.bit_count() for k,v in enumerate(y)]


def detector(field):
    k=max(range(len(field)),key=lambda j: abs(field[j]))
    return k+len(field)*(field[k]<0)


def continuous(n):
    # 64 Taylor terms after the constant. No factorization or axis
    # cycling. G has one signed edge per dimension at every site.
    m=n.bit_length()-1
    neighbors=[[(i^(1<<k),-1 if i&(1<<k) else 1) for k in range(m)] for i in range(n)]
    worst=0.
    for j in range(n):
        term=[float(i==j) for i in range(n)]
        total=term[:]
        for power in range(1,65):
            term=[pi/(4*power)*sum(s*term[k] for k,s in row) for row in neighbors]
            total=[a+b for a,b in zip(total,term)]
        for i,v in enumerate(total):
            expected=(-1)**(i.bit_count()+(i&j).bit_count())/sqrt(n)
            worst=max(worst,abs(v-expected))
    assert worst<1e-12
    print(n,'basis vectors, max absolute endpoint error',worst)


def exhaustive():
    masks=[sum(1<<j for j in range(16) if (j&k).bit_count()%2) for k in range(16)]
    wrong=0
    for x in range(65536):
        scores=[16-2*(x^p).bit_count() for p in masks]
        assert motion(x,16)==scores
        wrong+=detector(motion(x,16,True))!=detector(scores)
    # All positive signs after tick one, with the convention zero => +1.
    # The even samples determine which half of the array has energy.
    for x in (0,0x5555):
        a=[1-2*(x>>i&1) for i in range(16)]
        assert all(u+v>=0 and v-u>=0 for u,v in zip(a[::2],a[1::2]))
    assert detector(motion(0,16))==0 and detector(motion(0x5555,16))==17
    print('16-site complete words',65536,'sign-only errors',wrong)


def generator(x):
    while True:
        x^=(x*8192)%2**32
        x^=x//131072
        x^=(x*32)%2**32
        yield x


def replay(seed,n,f):
    stream=generator(seed+n*101+337*f)
    h=2166136261
    off=clipped=ties=decoded=0
    for _ in range(512):
        if f:
            tag=next(stream)%(2*n)
            bits=[((tag&j).bit_count()+tag//n)%2 for j in range(n)]
            flips=set()
            while len(flips)<n*f//8:
                flips.add(next(stream)%n)
            x=sum((bits[j]^(j in flips))<<j for j in range(n))
        else:
            tag=-1
            x=sum(next(stream)<<(32*p) for p in range(n//32))
        field=motion(x,n)
        want=detector(field)
        best=max(map(abs,field))
        ties+=sum(abs(v)==best for v in field)>1
        decoded+=tag==want
        clipped+=detector(motion(x,n,True))!=want
        off+=want!=n*(x%2)
        for w in (x%2**32,x//2**32,want):
            h=((h^w)*16777619)%2**32
    return [h,0,0,off,clipped,ties,decoded]


def main():
    for n in (8,16,32,64):
        continuous(n)
    exhaustive()
    raw=HERE/'wave_boots.json'
    receipt=json.loads((GATE/'013.result.json').read_bytes())
    assert receipt['limits'].endswith(sha(raw))
    assert receipt['sha256']==sha(HERE/'wave_pairs.json')
    evidence=json.loads((HERE/'wave_pairs.json').read_bytes())
    assert evidence['plan_sha256']==sha(GATE/'013.plan.json')
    boots=json.loads(raw.read_bytes())['boots']
    stats=json.loads((HERE/'wave_costs.json').read_bytes())
    assert len(boots)==6
    out=['# Hypercube decoder timing ledger','','FRAME: calibration','CARRIER: software_orbit',
         'REPRO: python3 -B wave_audit.py','Research-Gate: diagnostic ledger for trial 013','',
         'Median guest ticks per job from six boots of 512 jobs each.',
         'Audited cost uses the median of paired sums. The fastest method',
         'on each side is selected separately before and after adding checks.',
         'See [the model and results](WAVE.md).','']
    for cell in range(6):
        n=32 if cell<3 else 64
        f=cell%3
        family=['uniform','light','boundary'][f]
        key=f'13141-13146-{n}-{family}'
        summary=stats[key]
        blocks=[]
        signals=[]
        for seed,boot in enumerate(boots,13141):
            assert boot['seed']==seed
            ok,*rows,end=boot['serial'].splitlines()
            assert (ok,len(rows),end)==('OK',6,'PASS')
            length,kind,count,*r=map(int,rows[cell].split())
            assert (length,kind,count,len(r))==(n,f,512,31)
            assert r[-7:]==replay(seed,n,f)
            signals.append(r[-4:])
            blocks.append([a*2**32+b for a,b in zip(r[:24:2],r[1:24:2])])
        out.extend([f'## {n} sites, {family}','','| Method | Job | Check | Audited |','|---|---:|---:|---:|'])
        for j,name in enumerate(NAMES):
            v=summary['arms'][name]
            task=[b[2*j] for b in blocks]
            check=[b[2*j+1] for b in blocks]
            costs=[median(a)/512 for a in [task,check,[t+c for t,c in zip(task,check)]]]
            assert costs==[v[k] for k in ('ticks','audit','audited_total')]
            out.append('| '+name+' | '+' | '.join(f'{t:,.2f}' for t in costs)+' |')
        out.extend(['','| Seed | Direct | Motion | Motion / direct | Including checks |',
                    '|---|---|---|---:|---:|'])
        for j,b in enumerate(blocks):
            t=b[::2]
            a=[x+y for x,y in zip(t,b[1::2])]
            r=min(t[4:])/min(t[:4])
            v=min(a[4:])/min(a[:4])
            assert r==summary['ratios'][j] and v==summary['audited'][j]
            out.append(f'| {13141+j} | {NAMES[t.index(min(t[:4]))]} | {NAMES[4+t[4:].index(min(t[4:]))]} | {r:.4f} | {v:.4f} |')
        out.append('')
        assert list(map(sum,zip(*signals)))==list(summary['controls'].values())
        ratios=summary['ratios']
        assert median(ratios)==evidence['rows'][key]['candidate']['value']
        assert max(abs(x-median(ratios)) for x in ratios)==evidence['rows'][key]['uncertainty']
        print(n,family,len(blocks),'paired boots, audited wins',sum(x<1 for x in summary['audited']))
    table=HERE/'WAVE_TABLES.md'
    if sys.argv[1:]==['--write']:
        with table.open('x') as stream:
            stream.write('\n'.join(out))
    else:
        assert not sys.argv[1:] and table.read_text()=='\n'.join(out)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Use python3 -B wave_audit.py')
    main()
