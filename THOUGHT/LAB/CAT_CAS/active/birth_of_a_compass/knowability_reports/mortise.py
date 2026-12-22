"""Test inherited observations against every possible last instrument.

FRAME: readout
OFF-FRAME: exact access under deletion of previously discovered relations
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error mortise.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, test necessity of an observed relation after recompilation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous software measurement, no hardware claim
"""
from collections import Counter,defaultdict
from itertools import combinations,combinations_with_replacement,product
import json
from random import Random
from resource import getrusage,RUSAGE_SELF
import sys
from time import monotonic,process_time

from audit_linotype import ROOT,blocks,read,seal,pack,open_record,KIND,MODES,digest
from linotype import join,edges,build,choose,update,reset
from linotype_links import SHA,layer
from linotype_proof import apply,scan
from linotype_witness import gram

LINKS = '897aef5f34b17d445b7a81dd59e1b0e36c61de34c50085c02affe9a4ccb8c985'
KINDS = ('strict','generous','single','one_changed')


def legal(p):
    a,b = p
    return min(a,b)>=0 and a!=b


def compatible(pairs):
    return all(legal(p) for p in pairs) and not (
        {a for a,b in pairs}&{b for a,b in pairs})


def windows(rows,n):
    d = Counter()
    for r in rows:
        s = [-1]+r+[-1]
        d.update(zip(*(s[i:] for i in range(n))))
    return d


def changed(a,b,n):
    left,right = windows(a,n),windows(b,n)
    return [k for k in left.keys()|right.keys() if left[k]!=right[k]]


def basis(a,b):
    # Each item suffices alone. The knockout has to hit every item.
    triples = changed(a,b,3)
    singles = {p for w in triples for p in (w[:2],w[1:]) if legal(p)}
    if triples and all(-1 not in w for w in triples):
        assert len(singles)>=2
    out = {(p,) for p in singles}
    for w in changed(a,b,4):
        pair = {w[:2],w[2:]}
        if pair.isdisjoint(singles) and compatible(pair):
            out.add(tuple(sorted(pair)))
    return tuple(sorted(out,key=lambda p:(len(p),p)))


def escape(clauses,drop):
    return next((p for p in clauses if drop.isdisjoint(p)),None)


def ruleset(pairs,start):
    assert compatible(pairs)
    return dict(enumerate(sorted(pairs),start))


def small(q,n):
    groups = defaultdict(list)
    for x,y in combinations_with_replacement(product(range(q),repeat=n),2):
        rows = [list(x),list(y)]
        groups[tuple(sorted(edges(rows).items()))].append(rows)
    ops = [(x,y) for x in range(q) for y in range(q) if x!=y]
    subsets = [frozenset(p for i,p in enumerate(ops) if mask>>i&1)
               for mask in range(1<<len(ops))]
    programs = [(p,ruleset(p,q)) for p in subsets if compatible(p)]
    total = pairs = distinctions = 0
    for bucket in groups.values():
        for x,y in combinations(bucket,2):
            pairs += 1
            truth = [p for p,r in programs if scan(apply(x,r))!=scan(apply(y,r))]
            clauses = basis(x,y)
            for banned in subsets:
                yes = any(banned.isdisjoint(p) for p in truth)
                assert yes==(escape(clauses,banned) is not None)
                total += 1
                distinctions += yes
    x,y = [[0],[1,0,0]],[[0,0],[1,0]]
    assert edges(x)==edges(y) and basis(x,y)==(((1,0),),)
    return dict(pairs=pairs,programs=len(programs),checks=total,distinctions=distinctions)


def history(raw,log,mode):
    states = []
    fit,table,start = reset(),edges(raw),256
    assert read(table)[1]==log['tables'][0]
    for i,left in enumerate(log['left']):
        assert choose(table,fit,mode)==left
        rules = build(table,left,start)
        raw = join(raw,rules)
        nxt = edges(raw)
        assert read(nxt)[1]==log['tables'][i+1]
        start += len(rules)
        states.append((fit,table,rules,nxt,start))
        if mode=='live':
            fit = update(fit,table,rules,nxt)
        table = nxt
    assert len(states)==4
    return states


def exposures(diff,state):
    fresh,actual = state[2:4]
    generous = frozenset(p for p in diff if legal(p) and actual[p] and
                         (p[0] in fresh or p[1] in fresh))
    strict = frozenset(p for p in generous if actual[p]+diff[p]==0)
    return strict,generous


class Index:
    def __init__(self,single):
        self.single = single
        self.by_edge = defaultdict(dict)

    def insert(self,drop,route):
        for p in drop:
            key = frozenset([p]) if self.single else drop
            row = self.by_edge[p]
            if len(row.get(key,()))<len(route):
                row[key] = route

    def extend(self,clauses):
        best = ()
        for p in clauses[0]:
            for drop,route in self.by_edge.get(p,{}).items():
                if len(route)>len(best) and escape(clauses,drop) is None:
                    best = route
        return best


def indices():
    return [Index(i>=2) for i in range(4)]


def census(raw,states):
    prev = indices()
    paths = [()]*4
    counts = []
    for t in range(1,5):
        current = indices()
        nodes,stats = layer(raw,states,t)
        stats = Counter(stats)
        for w in nodes:
            drops = exposures(w['diff'],states[t-1])
            stats['presence'] += int(bool(drops[0]))
            clauses = basis(w['a'],w['b']) if t>1 else ()
            if t>1:
                assert clauses
                stats['single_possible'] += int(any(
                    all(p in c for c in clauses) for p in clauses[0]))
            for j,idx in enumerate(prev):
                chain = idx.extend(clauses) if t>1 else ()
                if chain:
                    stats[KINDS[j]] += 1
                route = chain+((t,*w['key']),)
                if len(route)>len(paths[j]):
                    paths[j] = route
                if t<4:
                    current[j].insert(drops[j%2],route)
        prev = current
        counts.append(dict(stats))
        del nodes
    assert len(paths[2])<=len(paths[0])<=len(paths[1])
    assert len(paths[2])<=len(paths[3])<=len(paths[1])
    return dict(zip(KINDS,paths)),counts


def swap(raw,key):
    t,k,i,j = key
    width = 2**t
    assert 0<=i<j<len(raw) and width-1<=k<64
    assert raw[i][k-width+1:k]==raw[j][k-width+1:k]
    other = raw.copy()
    other[i],other[j] = raw[i][:k]+raw[j][k:],raw[j][:k]+raw[i][k:]
    assert gram(raw,width)==gram(other,width)
    return other


def validate(raw,states,key):
    t,k,i,j = key
    other = swap(raw,key)
    real = raw
    for s in states[:t-1]:
        assert scan(real)==scan(other)==s[1]
        real,other = apply(real,s[2]),apply(other,s[2])
    state = states[t-1]
    assert scan(real)==scan(other)==state[1]
    actual,alt = scan(apply(real,state[2])),scan(apply(other,state[2]))
    assert actual==state[3] and actual!=alt
    diff = alt.copy()
    diff.subtract(actual)
    diff = {p:d for p,d in diff.items() if d}
    assert any(x in state[2] and (t==1 or set(state[2][x])&states[t-2][2].keys())
               for p in diff for x in p)
    clauses = basis([real[i],real[j]],[other[i],other[j]])
    assert clauses and any(set(c)<=set(state[2].values()) for c in clauses)
    return real,other,clauses,exposures(diff,state)


def knockout(state,a,b,clauses,drop):
    start = state[4]
    bypass = escape(clauses,drop)
    actual = set(state[2].values())
    removed = ruleset(actual-drop,start)
    same = scan(apply(a,removed))==scan(apply(b,removed))
    if bypass:
        alt = ruleset(bypass,start)
        assert scan(apply(a,alt))!=scan(apply(b,alt))
    else:
        assert same and actual&drop
    sham = sorted(p for p in state[1] if legal(p) and p not in actual and p not in drop)
    if len(sham)>=len(drop):
        neutral = ruleset(actual-set(sham[:len(drop)]),start)
        assert scan(apply(a,neutral))!=scan(apply(b,neutral))
    return dict(ban=sorted(drop),bypass=bypass,cut_blind=same,
                sham=len(sham)>=len(drop),separators=len(clauses))

def vocabulary(states):
    words = {i:bytes([i]) for i in range(256)}
    for s in states:
        for k,(a,b) in s[2].items():
            words[k] = words[a]+words[b]
    return words


def alt_programs(logs):
    out = []
    for mode in MODES:
        words = vocabulary(logs[mode])
        out.append([{(words[x],words[y]) for x,y in s[2].values()} for s in logs[mode]])
    return out


def cold(raw,key,states,drop,plans):
    t,_,i,j = key
    other = swap(raw,key)
    original = vocabulary(states)
    block = {(original[x],original[y]) for x,y in drop}
    # Restrict attention to the two rows on which the populations differ.
    # Every proposed selective program is verified again on all rows.
    rng = Random(31831)
    for trial in range(256):
        a,b = [raw[i],raw[j]],[other[i],other[j]]
        words = {z:bytes([z]) for z in range(256)}
        script,start = [],256
        for step in range(t-1):
            tab = edges(a)
            assert tab==edges(b)
            colors = {v for v in sorted(k for k,l in tab if k>=0) if rng.getrandbits(1)}
            pairs = set()
            for x,y in sorted(tab):
                if not legal((x,y)):
                    continue
                tag = (words[x],words[y])
                if tag in block:
                    continue
                if trial<len(plans):
                    if tag in plans[trial][step]:
                        pairs.add((x,y))
                elif x in colors and y not in colors:
                    pairs.add((x,y))
            if not compatible(pairs):
                break
            r = ruleset(pairs,start)
            start += len(r)
            script.append(r)
            for z,(x,y) in r.items():
                words[z] = words[x]+words[y]
            a,b = join(a,r),join(b,r)
        else:
            assert edges(a)==edges(b)
            options = basis(a,b)
            choice = next((c for c in options if
                           all((words[x],words[y]) not in block for x,y in c)),None)
            if choice:
                script.append(ruleset(choice,start))
                u,v = raw,other
                for step,r in enumerate(script):
                    assert scan(u)==scan(v)
                    assert all((words[x],words[y]) not in block for x,y in r.values())
                    u,v = apply(u,r),apply(v,r)
                assert scan(u)!=scan(v)
                return dict(trials=trial+1,route=[list(r.values()) for r in script])
    return dict(trials=256,route=None)


def trace(raw,states,path,kind=None,plans=None):
    steps = []
    previous = None
    last = 0
    for key in path:
        a,b,clauses,current = validate(raw,states,key)
        t = key[0]
        row = dict(key=key)
        if previous is not None:
            assert t==last+1
            if kind is None:
                for name,ban in zip(KINDS[:2],previous):
                    row[name] = knockout(states[t-1],a,b,clauses,ban)
            else:
                idx = KINDS.index(kind)
                ban = previous[idx%2]
                if idx>=2:
                    ban = next({e} for e in sorted(ban) if not escape(clauses,{e}))
                row['test'] = knockout(states[t-1],a,b,clauses,ban)
                assert row['test']['bypass'] is None
                if idx==0:
                    row['rewrite'] = cold(raw,key,states,ban,plans)
        steps.append(row)
        previous,last = current,t
    return steps


def main(mode):
    assert __debug__ and mode in ('check','record')
    start = monotonic()
    toy = [small(2,4),small(3,3)]
    print(toy,flush=True)
    data = open_record((ROOT/'linotype.holo').read_bytes(),SHA,KIND)
    linked = (ROOT/'linotype_links.json').read_bytes()
    assert digest(linked)==LINKS
    links = json.loads(linked)
    out = dict(controls=toy)
    seen = set()
    for k,ext in [('splice-python',b'.py'),('splice-lean',b'.lean')]:
        results = []
        for i,((tag,raw),bank) in enumerate(zip(blocks(ext,seen),data[k],strict=True)):
            assert tag==bank['source']
            logs = {m:history(raw,bank[m],m) for m in MODES}
            plans = alt_programs(logs)
            row = {}
            for name in ('early','path'):
                path = [(w['step'],*w['swap']) for w in links[k][i][name]]
                row[name] = trace(raw,logs['live'],path)
            for m,states in logs.items():
                paths,stats = census(raw,states)
                witnesses = {j:trace(raw,states,p,j,plans) for j,p in paths.items()}
                row[m] = dict(stats=stats,witnesses=witnesses)
            results.append(row)
            print(k,i,[tuple(len(w) for w in row[m]['witnesses'].values()) for m in MODES],
                  round(monotonic()-start,2),flush=True)
        out[k] = results
    seal('mortise.json',pack(out)+b'\n',mode=='record')
    print('wall',monotonic()-start,'cpu',process_time(),'RSS KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
