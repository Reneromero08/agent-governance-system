"""Retrospective search and full-bank verification for all tail splice locations.

FRAME: readout
OFF-FRAME: residual order of archived byte streams under local composition
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error linotype_links.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generate the next observable by operating on the traces
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous software measurement, no hardware claim
"""
import sys
from collections import Counter
from time import process_time,monotonic
from resource import getrusage,RUSAGE_SELF

from audit_linotype import ROOT,blocks,read,seal,pack,open_record,KIND
from linotype import reset,update,choose,build,join,edges
from linotype_proof import scan,splices,follow,price

SHA = '6116c4398e8de0d289cdaa693496f7a1084d1a2e4e250db642cd8f097dc0d152'


def compile_log(raw,log):
    states = []
    fit = reset()
    table = edges(raw)
    next_id = 256
    assert read(table)[1]==log['tables'][0]
    for i,recorded in enumerate(log['left']):
        left = choose(table,fit,'live')
        assert left==recorded
        rules = build(table,left,next_id)
        next_id += len(rules)
        raw = join(raw,rules)
        nxt = edges(raw)
        assert read(nxt)[1]==log['tables'][i+1]
        states.append((fit,table,rules,nxt,next_id))
        fit = update(fit,table,rules,nxt)
        table = nxt
    return states


def transform(rows,index):
    output = []
    for r in rows:
        p = [index.get(x) for x in zip(r,r[1:])]
        output.append([r[i] if v is None else v for i,v in enumerate(p+[None])
                       if not i or p[i-1] is None])
    return output


def inverse(rules):
    return {v:k for k,v in rules.items()}


def layer(raw,states,t):
    rules = states[t-1][2]
    eligible = {k for k,v in rules.items() if t==1 or any(u in states[t-2][2] for u in v)}
    indices = [inverse(s[2]) for s in states[:t]]
    nodes,seen = [],set()
    stats = Counter()
    for h,(key,a,b) in enumerate(splices(raw,t)):
        stats['visited'] += 1
        if a==b[::-1]:
            stats['identity'] += 1
            stats['early_identity'] += int(h<128)
            continue
        # Several matching offsets can give the very same exchange.
        event = (key[1:],tuple(map(bytes,b)))
        if event in seen:
            continue
        seen.add(event)
        stats['distinct'] += 1
        for op in indices:
            assert scan(a)==scan(b)
            pre_a,pre_b = a,b
            a,b = transform(a,op),transform(b,op)
        diff = scan(b)
        diff.subtract(scan(a))
        diff = {k:v for k,v in diff.items() if v}
        cells = sorted(k for k in diff if eligible.intersection(k))
        if cells:
            nodes.append(dict(key=key,cell=cells[0],diff=diff,a=pre_a,b=pre_b,early=h<128))
    stats['qualifying'] = len(nodes)
    return nodes,dict(stats)


def search(levels,states):
    calls = 0
    cache = [{} for _ in states]
    unresolved = False
    best = []
    ceiling = run = 0
    for level in levels:
        run = run+1 if level else 0
        ceiling = max(ceiling,run)
    # Paths carried upward from their terminal node. At each level only
    # one best continuation per node matters to any incoming edge.
    suffixes = []
    for i in reversed(range(len(levels))):
        frontier = []
        for w in levels[i]:
            node = (i,w)
            top = [node]
            if suffixes:
                key = tuple(sorted(w['diff'].items()))
                if key not in cache[i]:
                    if calls==2048:
                        unresolved = True
                        frontier.append(top)
                        continue
                    calls += 1
                    other = follow(states[i],w)
                    cache[i][key] = inverse(other) if other!=states[i+1][2] else None
                op = cache[i][key]
                if op is not None:
                    for rest in suffixes:
                        adj = rest[0][1]
                        if scan(transform(adj['a'],op))==scan(transform(adj['b'],op)):
                            top = [node]+rest
                            break
            frontier.append(top)
            if len(top)>len(best):
                best = top
                if len(best)==ceiling:
                    return best,calls,ceiling,ceiling
        suffixes = sorted(frontier,key=len,reverse=True)
        # Longer paths might still start at a shallower level.
    return best,calls,ceiling if unresolved else len(best),ceiling


def windows(rows,n):
    out = Counter()
    for row in rows:
        seq = [-1]+row+[-1]
        out.update(tuple(seq[i:i+n]) for i in range(len(seq)-n+1))
    return out


def confirm(raw,states,path):
    hits = []
    grant = None
    for i,w in path:
        offset,a,b = w['key']
        other = raw.copy()
        other[a],other[b] = raw[a][:offset]+raw[b][offset:],raw[b][:offset]+raw[a][offset:]
        for k in range(1,2**(i+1)+1):
            assert windows(raw,k)==windows(other,k)
        world = raw
        for old in states[:i]:
            world,other = join(world,old[2]),join(other,old[2])
            assert edges(world)==edges(other)
        fit,table,rules,expected,start = states[i]
        assert edges(other)==edges(world)==table
        if grant is not None:
            assert grant!=rules and edges(join(world,grant))==edges(join(other,grant))
        actual,changed = edges(join(world,rules)),edges(join(other,rules))
        assert actual==expected and actual!=changed
        diff = changed.copy()
        diff.subtract(actual)
        assert w['diff']=={k:v for k,v in diff.items() if v}
        cell = w['cell']
        assert diff[cell] and any(u in rules and (i==0 or
                   set(rules[u]).intersection(states[i-1][2])) for u in cell)
        entry = dict(step=i+1,swap=w['key'],cell=cell,hits=[actual[cell],changed[cell]],
                     bits=[price(actual)[0],price(changed)[0]])
        if i<path[-1][0]:
            color = choose(changed,update(fit,table,rules,changed),'live')
            grant = build(actual,color,start)
            entry['changed_rules'] = len(set(grant.values())^set(states[i+1][2].values()))
        hits.append(entry)
    return hits


def audit(raw,log):
    states = compile_log(raw,log)
    levels,stats = zip(*(layer(raw,states,t) for t in range(1,5)))
    path,calls,upper,ceiling = search(levels,states)
    assert len(path)<=upper<=ceiling
    # Recheck the original 128 independently of the broader diagnostic.
    # These answers were already eligible in the original frozen search.
    early = [[w for w in level if w['early']] for level in levels]
    first,_,limit,_ = search(early,states)
    assert limit==len(first)
    return dict(path=confirm(raw,states,path),early=confirm(raw,states,first),
                calls=calls,stats=stats,upper=upper,ceiling=ceiling)


def main(mode):
    assert __debug__ and mode in ('record','check')
    start = monotonic()
    data = open_record((ROOT/'linotype.holo').read_bytes(),SHA,KIND)
    seen = set()
    out = {}
    for key,ext in [('splice-python',b'.py'),('splice-lean',b'.lean')]:
        out[key] = []
        for i,((tag,raw),log) in enumerate(zip(blocks(ext,seen),data[key],strict=True)):
            assert tag==log['source']
            case = audit(raw,log['live'])
            out[key].append(case)
            print(key,i,len(case['path']),case['upper'],case['ceiling'],case['calls'],
                  round(monotonic()-start,2),flush=True)
    seal('linotype_links.json',pack(out)+b'\n',mode=='record')
    print('wall',monotonic()-start,'cpu',process_time(),'RSS KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
