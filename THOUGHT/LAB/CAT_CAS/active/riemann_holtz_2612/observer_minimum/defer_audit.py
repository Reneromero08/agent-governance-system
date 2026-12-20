"""Replay using enumerated subsets of block inversions.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B defer_audit.py
"""
from collections import Counter,defaultdict
from statistics import median
from pathlib import Path
import json
import sys
from bend_audit import exhaustive, generator, words, sha, choices

HERE=Path(__file__).resolve().parent
GATE=HERE.parents[3]/'_research/gates/observer-minimum'
NAMES='explicit_pairs direct fixed_direct passive field roundtrip'.split()


def prepare():
    dist,upper=exhaustive()
    for i in range(9):
        d=[i%3,i//3]
        upper[2,i]=[min(c+2*sum(t!=1 and (t==2)!=bool((m^s)&(1<<j))
                                  for j,t in enumerate(d)) for s,c in choices(2)) for m in words(2)]
    first=[[dist[x^m] for m in words(8)] for x in range(256)]
    return first,upper


def step(n,base,keys,initial=False):
    # Treat each lower block as eight signed hypotheses. Enumerate
    # admissible flips to get the upper costs for each low frequency.
    low=[first[x] if initial else upper[8,x] for x in keys]
    digits=[0]*n
    total=n*base
    best=1<<64
    for i in range(8):
        key=add=0
        for row in reversed(low):
            a,b=row[2*i:2*i+2]
            add+=min(a,b)
            key=3*key+1+(a>b)-(a<b)
        high=upper[n//8,key]
        for j in range(n//8):
            k=j*8+i
            a,b=high[2*j:2*j+2]
            digits[k]=1+(a>b)-(a<b)
            total+=add+min(a,b)
            best=min(best,256*(base+add+min(a,b))+2*k+(a>b))
    return total,tuple(digits),best


def blocks(d):
    return tuple(sum(x*3**i for i,x in enumerate(d[j:j+8])) for j in range(0,len(d),8))


def run(x,n,r):
    state=tuple(2*(x>>i&1) for i in range(n))
    seen={state}
    base=0
    for t in range(1,r+1):
        keys=x.to_bytes(n//8,'little') if t==1 else blocks(state)
        base,state,answer=step(n,base,keys,t==1)
        seen.add(state)
        yield answer,base,state,len(seen)<t+1


def ambiguity():
    # Exhaust the input distribution. A modal target for each available
    # observation maximizes exact hits, even with unrestricted computation.
    groups=defaultdict(lambda:defaultdict(Counter))
    example={}
    witness=None
    repeated=Counter()
    late=defaultdict(lambda:defaultdict(Counter))
    for x in range(65536):
        values=list(run(x,16,8))
        a,b,d,_=values[0]
        richer=(a,b,d[a%256//2])
        for t in (2,8):
            y,_,_,repeat=values[t-1]
            repeated[t]+=repeat
            for name,obs in [('answer',a),('answer+base+trit',richer)]:
                groups[t,name,'complete'][obs][y]+=1
                groups[t,name,'message'][obs][y%256]+=1
        for t in range(1,8):
            # Additional diagnostic. How much is lost at each possible cut?
            late[t][values[t-1][0]][values[-1][0]]+=1
        results=tuple(v[0] for v in (values[1],values[7]))
        old=example.setdefault(richer,(x,results))
        if witness is None and all(u%256!=v%256 for u,v in zip(old[1],results)):
            witness=(richer,old,(x,results))
    for (t,name,target),g in groups.items():
        print(t,name,target,'classes',len(g),'ambiguous',sum(len(c)>1 for c in g.values()),
              'optimal hits',sum(max(c.values()) for c in g.values()),'max alternatives',max(map(len,g.values())))
    for t,g in late.items():
        print('to stage eight from',t,'classes',len(g),'optimal hits',
              sum(max(v.values()) for v in g.values()),'max alternatives',max(map(len,g.values())))
    assert witness
    print('Same answer, base, winning trit then distinct messages',witness,'repeats',repeated)


def replay(seed,n,r,f):
    stream=generator(seed+n*109+877*f+3911*r)
    patterns=words(n)
    h=2166136261
    changes=messages=repeats=0
    for _ in range(128):
        if f:
            x=patterns[next(stream)%(2*n)]
            flips=set()
            while len(flips)<n//8:
                flips.add(next(stream)%n)
            x^=sum(1<<j for j in flips)
        else:
            x=sum(next(stream)<<(32*i) for i in range(n//32))
        rows=list(run(x,n,r))
        early,base,state,_=rows[0]
        want,_,_,repeat=rows[-1]
        repeats+=repeat
        k=early%256//2
        d=[1]*n
        d[k]=state[k]
        for t in range(1,r):
            base,d,cut=step(n,base,blocks(d))
        changes+=cut!=want
        messages+=cut%256!=want%256
        for value in (x,want,cut):
            for v in (value%2**32,value//2**32):
                h=((h^v)*16777619)%2**32
    return [h,0,0,changes,messages],repeats


def main():
    global first,upper
    first,upper=prepare()
    raw=HERE/'defer_boots.json'
    receipt=json.loads((GATE/'016.result.json').read_bytes())
    assert receipt['limits'].endswith(sha(raw))
    boots=json.loads(raw.read_bytes())['boots']
    stats=json.loads((HERE/'defer_costs.json').read_bytes())
    path=HERE/'defer_pairs.json'
    assert sha(path)==receipt['sha256']
    evidence=json.loads(path.read_bytes())
    assert evidence['plan_sha256']==sha(GATE/'016.plan.json')
    out=['# Deferred readout timing ledger','','FRAME: calibration','CARRIER: software_orbit',
         'REPRO: python3 -B defer_audit.py','Research-Gate: diagnostic ledger for trial 016','',
         'Median guest counter ticks per job across six boots of 128 jobs per cell.',
         'Common checks cover output, guards and input. Internal checks inspect',
         'the restored state or the terminal field when applicable. Totals are',
         'medians of sums. Ratios divide by the fastest direct method per boot,',
         'except for passive / direct which compares matched loops. The last',
         'column uses all checks on both sides. See [report](DEFER.md).','']
    for cell in range(8):
        n=(32,64)[cell//4]
        r=(2,8)[cell//2%2]
        f=cell%2
        family=['uniform','planted'][f]
        key=f'16511-16516-{n}-{r}-{family}'
        summary=stats[key]
        batches=[]
        repeats=changes=messages=0
        for seed,boot in enumerate(boots,16511):
            assert boot['seed']==seed
            ok,*rows,end=boot['serial'].splitlines()
            assert (ok,len(rows),end)==('OK',8,'PASS')
            length,depth,kind,count,*row=map(int,rows[cell].split())
            assert (length,depth,kind,count,len(row))==(n,r,f,128,41)
            expected,cycles=replay(seed,n,r,f)
            assert row[-5:]==expected
            repeats+=cycles
            changes+=row[-2]
            messages+=row[-1]
            batches.append([a*2**32+b for a,b in zip(row[:36:2],row[1:36:2])])
        assert (changes,messages)==(summary['changed'],summary['message_changed'])
        out.extend([f'## {n} sites, {r} stages, {family}','',
                    f'Of 768 cases, {changes} changed answers, {messages} changed messages and {repeats} repeated phase vectors within the original trajectory.','',
                    '| Method | Job | Check | Job + check | Internal | All |',
                    '|---|---:|---:|---:|---:|---:|'])
        for j,name in enumerate(NAMES):
            v=summary['arms'][name]
            task=[b[3*j] for b in batches]
            check=[b[3*j+1] for b in batches]
            extra=[b[3*j+2] for b in batches]
            costs=[median(a)/128 for a in [task,check,[t+c for t,c in zip(task,check)],extra,
                                          [t+c+e for t,c,e in zip(task,check,extra)]]]
            assert costs==[v[k] for k in ('ticks','audit','audited_total','internal_check','with_internal')]
            out.append('| '+name+' | '+' | '.join(f'{t:,.2f}' for t in costs)+' |')
        out.extend(['','| Seed | Best direct | Passive / direct | Field | Round trip | Best with checks | Best with all |',
                    '|---|---|---:|---:|---:|---:|---:|'])
        for j,b in enumerate(batches):
            t=b[::3]
            a=[x+y for x,y in zip(t,b[1::3])]
            both=[x+y for x,y in zip(a,b[2::3])]
            for arm,field in enumerate(('forward','inverse_included'),4):
                assert summary[field][j]==t[arm]/min(t[:3])
            assert summary['read_cost'][j]==t[3]/t[1]
            assert summary['explicit_over_field'][j]==t[0]/t[4]
            for v,field in zip((t,a,both),('ratios','audited','all_checks')):
                assert min(v[4:])/min(v[:3])==summary[field][j]
            out.append(f"| {16511+j} | {NAMES[t.index(min(t[:3]))]} | {t[3]/t[1]:.4f} | {summary['forward'][j]:.4f} | {summary['inverse_included'][j]:.4f} | {summary['audited'][j]:.4f} | {summary['all_checks'][j]:.4f} |")
        out.append('')
        ratios=summary['ratios']
        assert median(ratios)==evidence['rows'][key]['candidate']['value']
        assert max(abs(x-median(ratios)) for x in ratios)==evidence['rows'][key]['uncertainty']
        print(key,'repeat',repeats,'full checks wins',sum(x<1 for x in summary['all_checks']))
    ambiguity()
    table=HERE/'DEFER_TABLES.md'
    if sys.argv[1:]==['--write']:
        with table.open('x') as stream:
            stream.write('\n'.join(out))
    else:
        assert not sys.argv[1:] and table.read_text()=='\n'.join(out)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Use python3 -B defer_audit.py')
    main()
