"""Verify decisions on actual binary words, with an independent controller census.

FRAME: readout
OFF-FRAME: deciding which pooled sensor to buy after a stream of readings
CARRIER: catalytic_tape
REPRO: python3 -B audit_harbor.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-generated control distinctions and transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software relay, no hardware claim
"""
from collections import deque,defaultdict
from itertools import combinations,product
from functools import cache


@cache
def patterns(d,t):
    return [i for i in range(1<<d) if i.bit_count()==t]


@cache
def features(d,probe):
    k,r = probe
    return [((i&((1<<k)-1)).bit_count(),[(j&((1<<r)-1)).bit_count() for j in range(4)])
            for i in range(1<<d)]


@cache
def resolved(d,possible):
    candidates = [i for i in range(1<<d) if possible>>i&1]
    return sum(len({(x&s).bit_count() for x in candidates})==1 for s in range(1,1<<d))


def verify_device(d,m,law,handles,edges,menus):
    # Represent the exact relation as current word -> initial word bitset.
    words = range(1<<d)
    full = [tuple(1<<x for x in words)]
    for h in handles[1:]:
        by_current = [0]*(1<<d)
        for a,b in h:
            for t in patterns(d,b):
                by_current[t] |= sum(1<<x for x in patterns(d,a))
        full.append(tuple(by_current))
    assert len(set(full))==len(edges)
    assert set(range(1,len(edges)))=={j for row in edges for j in row if j>=0}
    labels = [[0]*len(menus)]
    for i,rel in enumerate(full):
        following = [[0]*len(rel) for _ in range(m)]
        for y,z in product(words,repeat=2):
            a = law[y.bit_count()*(d+1)+z.bit_count()]
            following[a][z] |= rel[y]
        for row,j in zip(following,edges[i],strict=True):
            assert (tuple(row)==full[j]) if j>=0 else not any(row)
        if not i:
            continue
        prices = {}
        for p in product(range(1,d+1),range(3)):
            cells = defaultdict(int)
            mass = defaultdict(int)
            for (signal,noise),bits in zip(features(d,p),rel,strict=True):
                if bits:
                    for extra in noise:
                        cells[signal+extra] |= bits
                        mass[signal+extra] += bits.bit_count()
            prices[p] = sum(mass[z]*resolved(d,bits) for z,bits in cells.items())
        labels.append([(prices[p]>prices[q])-(prices[p]<prices[q]) for p,q in menus])
    return labels


def product_check(edges,labels,program):
    rows,actions = program
    todo = [(0,0)]
    seen = set(todo)
    for i,k in todo:
        if any(b and int(b<0)!=a for b,a in zip(labels[i],actions[k],strict=True)):
            return False
        for j,h in zip(edges[i],rows[k],strict=True):
            if j>=0 and (j,h) not in seen:
                seen.add((j,h))
                todo.append((j,h))
    assert {i for i,k in seen}==set(range(len(edges)))
    return len(seen)


def short(edges,labels):
    reverse = defaultdict(list)
    dist = {}
    for pair in combinations(range(len(edges)),2):
        x,y = pair
        if any(a*b<0 for a,b in zip(labels[x],labels[y])):
            dist[pair] = 0
        for i,j in zip(edges[x],edges[y]):
            if i!=j and min(i,j)>=0:
                reverse[min(i,j),max(i,j)].append(pair)
    todo = deque(dist)
    while todo:
        key = todo.popleft()
        for prev in reverse[key]:
            if prev not in dist:
                dist[prev] = dist[key]+1
                todo.append(prev)
    return dist


def equality(edges,labels):
    classes = [0]*len(edges)
    while True:
        ids = {}
        nxt = []
        for signs,row in zip(labels,edges):
            key = (tuple(signs),tuple(classes[j] if j>=0 else -1 for j in row))
            nxt.append(ids.setdefault(key,len(ids)))
        if nxt==classes:
            return len(ids)
        classes = nxt


def direct(edges,labels):
    # Independently verify all binary tables. An ambiguous handle is one
    # that can reach both controller codes after different feasible words.
    passed = []
    for bits in product(range(2),repeat=4):
        rows = [bits[:2],bits[2:]]
        seen = [{0},set()]
        todo = [(0,0)]
        for i,k in todo:
            for j,h in zip(edges[i],rows[k]):
                if j>=0 and j not in seen[h]:
                    seen[h].add(j)
                    todo.append((j,h))
        if any(min(bits)<0<max(bits) for g in seen for bits in zip(*(labels[i] for i in g))):
            continue
        passed.append([list(bits),sorted(seen[0]&seen[1])])
    return passed


def check_recipes(edges,labels,events,dist):
    # Check that a new test actually separates its witness and all the
    # earlier selected tests had failed to do so.
    seen = set()
    longest = 0
    depth = []
    for x,y,proposal,parent,source,chosen,count in events:
        def run(i,test):
            word,j = test
            for a in word:
                i = edges[i][a]
                if i<0:
                    return 0
            return labels[i][j]
        assert (x,y) not in seen and run(x,proposal)*run(y,proposal)<0
        if parent>=0:
            assert parent<len(depth)
            word,j = events[parent][5]
            assert proposal[0][1:]==word and proposal[1]==j
        else:
            assert not proposal[0]
        assert source=='archive' or chosen==proposal
        v = [run(i,chosen) for i in range(len(edges))]
        old = len(seen)
        seen.update((i,j) for i,j in combinations(range(len(edges)),2) if v[i]*v[j]<0)
        assert len(seen)==old+count and (x,y) in seen
        shortest = dist[x,y]==len(chosen[0])
        height = (1 if parent<0 else (depth[parent]+1 if depth[parent] else 0))
        depth.append(height if shortest and source=='derived' else 0)
        longest = max(longest,depth[-1])
    return longest
