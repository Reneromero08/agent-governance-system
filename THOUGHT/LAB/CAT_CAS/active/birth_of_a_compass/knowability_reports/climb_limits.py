"""External checks of real detours, alternate reachable witnesses and costs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_climb.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing recursive construction of certified search bounds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sliding puzzles, no hardware claim
"""
from collections import deque, Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import json

ROOT=Path(__file__).resolve().parent


def neighbors(s,p,edges):
    pivot=s.index(p)
    for action,c in edges[pivot]:
        a=list(s)
        a[c],a[pivot]=a[pivot],a[c]
        yield action,tuple(a)


def cover(r,s):
    return all((v>>t)&1 for v,t in zip(r['mask'],s))


def verify_chain(lesson,board):
    edges=board['edges']
    p=board['pivot']
    rules=board['rules']
    assert rules==lesson['practice']['rules']
    chain=lesson['proof']['chain']
    print('chain',chain)
    # An explicit walk from the original practice witness to a distinct
    # instance satisfying the same predicate with a strictly new bound.
    for i in chain:
        r=rules[i]
        start=tuple(r['state'])
        todo=deque([(start,'')])
        used={start}
        alt=None
        while todo and len(used)<=100000:
            s,path=todo.popleft()
            if s!=start and cover(r,s) and not any(a['gain']>=r['gain'] and cover(a,s)
                                                    for a in rules[:i]):
                alt=(s,path)
                break
            for move,x in neighbors(s,p,edges):
                if x not in used:
                    used.add(x)
                    todo.append((x,path+str(move)))
        assert alt, i
        print(i,r['gain'],'via',alt[1], 'inspected',len(used))
    endpoint=rules[chain[-1]]
    blocked=lesson['proof']['blocked']
    for label,lim in [('at induction',chain[-1]),('at end',len(rules))]:
        after=max((a['gain'] for j,a in enumerate(rules[:lim]) if j not in blocked
                   and cover(a,endpoint['state'])),default=0)
        print('cut',len(blocked),label,'endpoint',after)
    # The proposal tree may grow far from any of the original starts.
    first=tuple(rules[chain[0]]['state'])
    assert any(first==tuple(s) for s,_,_,_,_ in lesson['practice']['log'])
    for parent,child in zip(chain,chain[1:]):
        assert rules[child]['source']==parent and parent in rules[child]['parents']
        assert tuple(rules[child]['state']) in dict(neighbors(tuple(rules[parent]['state']),p,edges)).values()
        assert lesson['proof']['proofs'][child]['without']<rules[child]['gain']


def exact(board,cases):
    p=board['pivot']
    edges=board['edges']
    n=len(edges)
    ds=[]
    for i in range(n):
        d=[n]*n
        d[i]=0
        q=[i]
        for x in q:
            for _,y in edges[x]:
                if d[y]>d[x]+1:
                    d[y]=d[x]+1
                    q.append(y)
        ds.append(d)
    rules=board['rules']
    masks=[(1<<len(rules))-1]*n
    blocks=[[0 for _ in range(n)] for _ in range(n)]
    # Independent bit sets indexed by the claimed residual, not rule order.
    gains=sorted(set(r['gain'] for r in rules),reverse=True)
    levels={v:sum(1<<j for j,r in enumerate(rules) if r['gain']==v) for v in gains}
    for j,r in enumerate(rules):
        for k,mask in enumerate(r['mask']):
            for t in range(n):
                if mask>>t&1:
                    blocks[k][t]|=1<<j
    goal=tuple(range(n))
    q=deque([goal])
    distance={goal:0}
    tally=Counter()
    matched=0
    witness={}
    clash=None
    signatures={}
    opt={}
    move_groups={}
    fork=None
    links=0
    while q:
        s=q.popleft()
        length=distance[s]
        base=sum(ds[k][t] for k,t in enumerate(s) if t!=p)
        bits=masks[0]
        for k,t in enumerate(s):
            bits &= blocks[k][t]
        matched|=bits
        extra=next((v for v in gains if bits&levels[v]),0)
        assert base+extra<=length
        assert (length-base)%2==0
        if extra>0:
            downhill=any(ds[u.index(p)][s[u.index(p)]]>ds[s.index(p)][s[u.index(p)]]
                         for _,u in neighbors(s,p,edges))
            tally['strict but downhill']+=downhill
        tally['strict']+=extra>0
        key=(s.index(p),base,bits)
        if key not in witness:
            witness[key]=(s,length)
        elif not clash and witness[key][1]!=length and extra>0:
            clash=(witness[key],s,length,base,extra,bits.bit_count())
        tally['base exact']+=base==length
        tally['exact']+=base+extra==length
        signatures[s]=key
        if length:
            opt[s]=sum(1<<a for a,z in neighbors(s,p,edges) if distance.get(z)==length-1)
            assert opt[s]
        if extra and not fork:
            # BFS has already populated every layer below length.
            optimal=tuple(a for a,z in neighbors(s,p,edges) if distance.get(z)==length-1)
            assert optimal
            choices=move_groups.setdefault((key,length),{})
            for first,old in choices.items():
                if not set(first).intersection(optimal):
                    fork=(old,first,s,optimal,base,extra,length,bits.bit_count())
                    break
            choices[optimal]=s
        for _,z in neighbors(s,p,edges):
            links+=1
            if z not in distance:
                distance[z]=length+1
                q.append(z)
    assert matched.bit_count()==len(rules)
    print('full graph',len(distance),links,tally,'same answers',clash)
    print('same bound and length, disjoint shortest actions',fork)
    # Exact observation refinement. Require a common optimal move per class.
    for s in (fork[0],fork[2]):
        print('witness',s,[(a,signatures[z][1],max(
            (v for v in gains if levels[v]&signatures[z][2]),default=0),distance[z])
            for a,z in neighbors(s,p,edges)])
    for mode in ('base','maximum','full'):
        names={}
        def observe(k):
            pivot,base,bits=k
            if mode=='base':
                return pivot,base
            if mode=='maximum':
                return pivot,base,next((v for v in gains if bits&levels[v]),0)
            return k
        code={s:names.setdefault(observe(k),len(names)) for s,k in signatures.items()}
        rounds=0
        while True:
            common={}
            for s,opts in opt.items():
                key=code[s]
                common[key]=common.get(key,15)&opts
            bad={k for k,v in common.items() if not v}
            print(mode,'radius',rounds,'classes',len(names),'conflicts',len(bad),
                  'affected',sum(v in bad for v in code.values()))
            if not bad:
                break
            before=len(names)
            names={}
            updated={}
            for s in code:
                key=(code[s],*(code[y] for _,y in neighbors(s,p,edges)))
                updated[s]=names.setdefault(key,len(names))
            if len(names)==before:
                break
            code=updated
            rounds+=1
    for r in cases:
        for out in r['results'].values():
            if out['path'] is not None:
                assert len(out['path'])==distance[tuple(r['start'])]


def main():
    assert __debug__
    raw=(ROOT/'climb_stream.jsonl').read_bytes()
    assert sha256(raw).hexdigest()=='7c90ace1ffd6deb5c5da39d106a12e6608c7aebc64b2729d37e874b4cd768b7b'
    rows=list(map(json.loads,raw.splitlines()))
    boards=json.loads((ROOT/'climb.holo').read_bytes())['geometry']['coordinates']
    for i in range(3):
        lesson=rows[i*258]
        board=boards[str(i)]
        verify_chain(lesson,board)
        cases=rows[258*i+1:258*i+257]
        if i==0:
            exact(board,cases)
        totals=rows[258*i+257]['counts']
        for mode,c in totals.items():
            result=[row['results'][mode] for row in cases]
            scores=sum(8000 if a['path'] is None else a['generated']+a['look']+len(a['path'])
                       for a in result)
            assert scores+c['calibration']+c['practice']+c['construction']==c['value']
            live=[row['results']['live'] for row in cases]
            print(mode,'trace changes, gains, losses',
                  sum(x['trace']!=y['trace'] for x,y in zip(live,result)),
                  sum(x['path'] is not None and y['path'] is None for x,y in zip(live,result)),
                  sum(x['path'] is None and y['path'] is not None for x,y in zip(live,result)))
        exposed={tuple(s) for s in lesson['practice']['starts']}
        gen=Random(937100+len(board['edges']))
        start=tuple(range(len(board['edges'])))
        exposed.add(start)
        for endpoint in lesson['practice']['starts']:
            x,prev=start,None
            for _ in range(gen.randint(6,36)):
                adj=list(dict(neighbors(x,board['pivot'],board['edges'])).values())
                nxt=gen.choice([y for y in adj if y!=prev] or adj)
                prev,x=x,nxt
                exposed.add(x)
            assert list(x)==endpoint
        # All calibration probes start from or lead to states at graph distance
        # no more than one plus the pivot eccentricity.
        visited={board['pivot']}
        queue=[start]
        for s in queue:
            for _,y in neighbors(s,board['pivot'],board['edges']):
                exposed.add(y)
                pos=y.index(board['pivot'])
                if pos not in visited:
                    visited.add(pos)
                    queue.append(y)
        for s,_,_,_,_ in lesson['practice']['log']:
            exposed.add(tuple(s))
            exposed.update(y for _,y in neighbors(s,board['pivot'],board['edges']))
        novel={tuple(r['start']):r for r in cases if tuple(r['start']) not in exposed}
        print('distinct outside calibration and practice',len(novel),
              {k:sum(r['results'][k]['path'] is not None for r in novel.values())
               for k in ('live','roots','pair','cut')})
        print('start overlap',sum(r['start'] in lesson['practice']['starts'] for r in cases),
              'unique',len(set(tuple(r['start']) for r in cases)))


if __name__=='__main__':
    main()
