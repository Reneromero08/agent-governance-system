"""Independent enumeration of flip sets, ambiguous senders, and raw timing replay.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B bend_audit.py
"""
from pathlib import Path
from itertools import combinations
from collections import Counter
from statistics import median
import json
import hashlib
import sys
import bend

HERE=Path(__file__).resolve().parent
GATE=HERE.parents[3]/'_research/gates/observer-minimum'
NAMES='tiled reduced fixed cycling moving'.split()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choices(n):
    # All subsets of internal dyadic intervals. Apply residual single
    # flips at the end. Repeating the same interval twice cannot help.
    subsets=[(0,0)]
    span=2
    while span<=n:
        for i in range(0,n,span):
            mask=((1<<span)-1)<<i
            subsets+=[(v^mask,c+2) for v,c in subsets]
        span*=2
    assert len(subsets)==1<<(n-1)
    return subsets


def words(n):
    return [sum((((k&j).bit_count()+b)%2)<<j for j in range(n))
            for k in range(n) for b in (0,1)]


def exhaustive():
    flips=choices(8)
    distance=[min(c+(x^s).bit_count() for s,c in flips) for x in range(256)]
    for x in range(256):
        assert bend.field(x,8)==[distance[x^w] for w in words(8)]
    # Verify the constants by brute force over all upper flip subsets.
    import re
    text=(HERE/'bend_data.inc').read_text()
    def array(name):
        vals=text.split(' '+name+'[',1)[1].split('{',1)[1].split('}',1)[0]
        return list(map(int,re.findall(r'\d+',vals)))
    local=array('octets')
    codes=array('trits')
    for x in range(256):
        for k in range(8):
            a=distance[x^words(8)[2*k]]
            b=distance[x^words(8)[2*k+1]]
            assert local[8*x+k]==a+256*b
            assert codes[8*x+k]==4*min(a,b)+(0 if a<b else 1 if a==b else 2)
    upper={}
    for n in (4,8):
        # Each forced wrong sign adds two. Free positions have no cost.
        rows=choices(n)
        masks=words(n)
        cache={}
        def residual(forced,negative):
            key=(forced,negative)
            if key not in cache:
                cache[key]=min(c+2*((s^negative)&forced).bit_count() for s,c in rows)
            return cache[key]
        entries=array('top'+str(n))
        assert len(entries)==3**n
        for key,value in enumerate(entries):
            d=[key//3**i%3 for i in range(n)]
            forced=sum(1<<i for i,v in enumerate(d) if v!=1)
            neg=sum(1<<i for i,v in enumerate(d) if v==2)
            scores=[residual(forced,(neg^m)&forced) for m in masks]
            upper[n,key]=scores
            assert min(c*256+16*(i//2)+i%2 for i,c in enumerate(scores))==value
    print('All 4096 eight-site scores, 2048 lower entries and 6642 upper entries match subset enumeration')
    return distance,upper


def ambiguous():
    for n in (32,64):
        counts=Counter()
        for pattern in words(n):
            for blocks in combinations(range(n//8),n//32):
                counts[pattern^sum(255<<(8*i) for i in blocks)]+=1
        assert set(counts.values())=={4}
        print(n,'sites before point flips',len(counts),'distinct words, four explanations each')


def order_test():
    def rev(i):
        return int(f'{i:05b}'[::-1],2)
    x=0xed6e52de
    a=bend.field(x,32)
    y=sum(((x>>i)&1)<<rev(i) for i in range(32))
    raw=bend.field(y,32)
    b=[raw[2*rev(i//2)+i%2] for i in range(64)]
    assert (a.index(min(a)),b.index(min(b)))==(10,40)
    assert (a[10],a[40],b[10],b[40])==(10,14,12,10)
    assert all((x^p).bit_count()==(y^words(32)[rev(i//2)*2+i%2]).bit_count()
               for i,p in enumerate(words(32)))
    x=0xdabe1c12850cd940
    a=bend.field(x,64)
    h=[(x^m).bit_count() for m in words(64)]
    assert a.index(min(a))==97 and h.index(min(h))==61
    assert (a[97],a[61],h[97],h[61])==(21,23,25,23)
    assert h.count(min(h))==a.count(min(a))==1


def generator(x):
    while True:
        x^=(x*8192)%2**32
        x^=x//131072
        x^=(x*32)%2**32
        yield x


def replay(seed,n,f):
    stream=generator(seed+n*109+877*f)
    patterns=words(n)
    h=2166136261
    different=strict=ties=plain_ties=recovered=linear=0
    for _ in range(512):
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
            tag=-1
            x=sum(next(stream)<<(32*i) for i in range(n//32))
        ds=[(x^w).bit_count() for w in patterns]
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
        best,old=min(scores),min(ds)
        a,b=scores.index(best),ds.index(old)
        different+=a!=b
        strict+=scores[b]>best
        ties+=scores.count(best)>1
        plain_ties+=ds.count(old)>1
        recovered+=tag==a
        linear+=tag==b
        for v in (x%2**32,x//2**32,256*best+a,256*old+b):
            h=((h^v)*16777619)%2**32
    return [h,0,0,different,strict,ties,plain_ties,recovered,linear]


def main():
    global dist,top
    dist,top=exhaustive()
    ambiguous()
    order_test()
    raw=HERE/'bend_boots.json'
    receipt=json.loads((GATE/'014.result.json').read_bytes())
    assert receipt['limits'].endswith(sha(raw))
    assert receipt['sha256']==sha(HERE/'bend_pairs.json')
    evidence=json.loads((HERE/'bend_pairs.json').read_bytes())
    assert evidence['plan_sha256']==sha(GATE/'014.plan.json')
    boots=json.loads(raw.read_bytes())['boots']
    stats=json.loads((HERE/'bend_costs.json').read_bytes())
    assert len(boots)==6
    out=['# Nonlinear decoder timing ledger','','FRAME: calibration','CARRIER: software_orbit',
         'REPRO: python3 -B bend_audit.py','Research-Gate: diagnostic ledger for trial 014','',
         'Median guest ticks per job from six boots of 512 jobs each.',
         'Audited cost uses the median of paired sums. The fastest method',
         'on each side is selected separately before and after adding checks.',
         'See [the model and results](BEND.md).','']
    for cell in range(6):
        n=32 if cell<3 else 64
        f=cell%3
        family=['uniform','single','burst'][f]
        key=f'14251-14256-{n}-{family}'
        summary=stats[key]
        blocks=[]
        signals=[]
        for seed,boot in enumerate(boots,14251):
            assert boot['seed']==seed
            ok,*rows,end=boot['serial'].splitlines()
            assert (ok,len(rows),end)==('OK',6,'PASS')
            length,kind,count,*r=map(int,rows[cell].split())
            assert (length,kind,count,len(r))==(n,f,512,29)
            assert r[-9:]==replay(seed,n,f)
            signals.append(r[-6:])
            blocks.append([a*2**32+b for a,b in zip(r[:20:2],r[1:20:2])])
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
            r=min(t[3:])/min(t[:3])
            v=min(a[3:])/min(a[:3])
            assert r==summary['ratios'][j] and v==summary['audited'][j]
            out.append(f'| {14251+j} | {NAMES[t.index(min(t[:3]))]} | {NAMES[3+t[3:].index(min(t[3:]))]} | {r:.4f} | {v:.4f} |')
        out.append('')
        assert list(map(sum,zip(*signals)))==list(summary['controls'].values())
        ratios=summary['ratios']
        assert median(ratios)==evidence['rows'][key]['candidate']['value']
        assert max(abs(x-median(ratios)) for x in ratios)==evidence['rows'][key]['uncertainty']
        print(n,family,len(blocks),'paired boots, audited wins',sum(x<1 for x in summary['audited']))
    table=HERE/'BEND_TABLES.md'
    if sys.argv[1:]==['--write']:
        with table.open('x') as stream:
            stream.write('\n'.join(out))
    else:
        assert not sys.argv[1:] and table.read_text()=='\n'.join(out)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Use python3 -B bend_audit.py')
    main()
