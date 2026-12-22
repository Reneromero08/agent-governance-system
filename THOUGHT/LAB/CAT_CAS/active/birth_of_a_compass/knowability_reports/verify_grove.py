"""Check the public transcripts, affected pairs and unlimited-depth controls.

FRAME: readout
OFF-FRAME: anonymous broadcast between nodes of two relabeled Lab trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_grove.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discovering new relational measurements for cross-frame transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from base64 import b64decode
from collections import Counter, defaultdict
from hashlib import sha256
import json
from zlib import decompress

from audit_vantage import ROOT,digest,open_record
from grove import ARMS, choose
from grove_bench import order,files,git,REV


KIND = 'compass.grove.v1'


def unpack(raw):
    outer = open_record(raw,digest(raw),KIND)
    return json.loads(decompress(b64decode(outer['payload'],validate=True)))


def classes(rows):
    material = list(rows)
    idx = {r:i for i,r in enumerate(sorted(set(material)))}
    return [idx[x] for x in material]


def links(children):
    parents = {v:i for i,kids in enumerate(children) for v in kids}
    assert sorted(parents)==list(range(1,len(children)))
    return [([parents[i]] if i else [])+kids for i,kids in enumerate(children)]


def readings(neighbors, values):
    return [tuple(values[j] for j in row) for row in neighbors]


def full(labels,neighbors):
    levels = [classes(labels)]
    for _ in range(10):
        levels.append(classes(zip(levels[-1],readings(neighbors,levels[-1]))))
    return levels


def recompile(labels, logs, arm):
    # Only anonymous packets, no topology or true correspondence.
    state = [(x,0,0,(0,)*x[2]) for x in labels]
    for t,entry in enumerate(logs):
        table,plan = choose(Counter(reversed(state)),t,arm)
        assert plan==entry['program']
        packet = iter(map(int,entry['inbox']))
        new = []
        for x,b in zip(state,map(int,entry['bits']),strict=True):
            assert table[x]==b
            a,s,p,kids = x
            new.append((a,(s<<1)|b,(p<<1)|next(packet),
                        tuple((v<<1)|next(packet) for v in kids)))
        assert next(packet,None) is None
        state = new


def replay(tree, logs, perm, neighbors, arm, check):
    labels,kids = tree
    assert len(logs)==10
    if check:
        recompile([labels[i] for i in perm],logs,arm)
    state = labels
    levels = [classes(labels)]
    signals = []
    for entry in logs:
        v = [0]*len(labels)
        for i,b in zip(perm,map(int,entry['bits']),strict=True):
            v[i] = b
        assert len(set(zip(levels[-1],v)))==len(set(levels[-1]))
        replies = readings(neighbors,v)
        receipt = ''.join(('' if i else '0')+''.join(map(str,replies[i])) for i in perm)
        assert entry['inbox']==receipt
        state = [(x,reply) for x,reply in zip(levels[-1],replies)]
        levels.append(classes(state))
        signals.append(v)
    return levels,signals


def proof(u,v,t,levels,signals,neighbors,ceiling):
    # Any sender code, even with unbounded width, respects the previous
    # full colors. Only one differing port can matter on this route.
    if t==0:
        return [[u,v]] if ceiling[0][u]!=ceiling[0][v] else None
    if ceiling[t-1][u]!=ceiling[t-1][v] or levels[t][u]==levels[t][v]:
        return None
    assert levels[t-1][u]==levels[t-1][v]
    pairs = list(zip(neighbors[u],neighbors[v],strict=True))
    diff = [i for i,(a,b) in enumerate(pairs) if ceiling[t-1][a]!=ceiling[t-1][b]]
    if len(diff)!=1:
        return None
    k, = diff
    x,y = pairs[k]
    pulse = signals[t-1]
    assert pulse[x]!=pulse[y]
    # Intervene only on the newest received coordinate. Keep all others.
    for i,(a,b) in enumerate(pairs):
        if i!=k:
            assert pulse[a]==pulse[b]
    tail = proof(x,y,t-1,levels,signals,neighbors,ceiling)
    return [[u,v,k]]+tail if tail else None


def witnesses(levels,signals,neighbors,ceiling):
    result = []
    for t in range(1,11):
        groups = defaultdict(list)
        for v,x in enumerate(ceiling[t-1]):
            groups[x].append(v)
        sizes = Counter(levels[t])
        found = []
        for u,x in enumerate(levels[t]):
            if sizes[x]!=1:
                continue
            for v in groups[ceiling[t-1][u]]:
                if v==u:
                    continue
                route = proof(u,v,t,levels,signals,neighbors,ceiling)
                if route:
                    found = route
                    break
            if found:
                break
        result.append(found)
    return result


def counts(levels):
    return [sum(v==1 for v in Counter(level).values()) for level in levels]


def inspect(panel,j,tree,row):
    labels,kids = tree
    n = len(labels)
    assert n>1
    neighbors = links(kids)
    ceiling = full(labels,neighbors)
    perms = [order(n,panel,j,i) for i in range(2)]
    scores = {}
    for arm in ARMS:
        a,b = row['arms'][arm]
        assert [r['program'] for r in a]==[r['program'] for r in b]
        levels,signals = replay(tree,a,perms[0],neighbors,arm,True)
        alt,other = replay(tree,b,perms[1],neighbors,arm,False)
        assert signals==other and levels==alt
        for t,c in enumerate(levels):
            assert len(set(zip(ceiling[t],c)))==len(set(ceiling[t]))
            # Canonical class ids come from the same initial types and
            # the same paid replies under both permutations.
            sizes = Counter(c)
            target = {alt[t][k]:h for h,k in enumerate(perms[1]) if sizes[alt[t][k]]==1}
            for i in perms[0]:
                if c[i] in target:
                    match = perms[1][target[c[i]]]
                    assert match==i and match!=(i+1)%n
        routes = witnesses(levels,signals,neighbors,ceiling)
        hits = counts(levels)
        scores[arm] = dict(hits=hits, area=sum(hits[1:]),depth=max(
            (i for i,r in enumerate(routes,1) if r),default=0),routes=routes,
            codebits=sum(len(r['program']['code']) for r in a))
    return dict(n=n,ceiling=counts(ceiling),scores=scores)


def verify(data):
    ledger = {}
    for panel,rows in data.items():
        assert len(rows)==16
        ledger[panel] = []
        for j,identity,tree in files(panel):
            row = rows[j]
            assert row['identity']==identity
            assert sha256(git('show',REV+':THOUGHT/LAB/'+identity['path'])).hexdigest()==identity['sha']
            ledger[panel].append(inspect(panel,j,tree,row))
        assert len(ledger[panel])==16
        print(panel,'recompiled and replayed',flush=True)
    return ledger


if __name__=='__main__':
    assert __debug__
    raw = (ROOT/'grove.holo').read_bytes()
    assert verify(unpack(raw))==json.loads((ROOT/'grove_ledger.json').read_bytes())
    print('replay verified',digest(raw))
