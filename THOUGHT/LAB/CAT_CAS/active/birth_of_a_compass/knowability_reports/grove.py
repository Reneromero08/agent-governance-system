"""Generate compatible worlds from anonymous records and compile a broadcast.

FRAME: readout
OFF-FRAME: anonymous broadcast between nodes of two relabeled Lab trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_grove.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discovering new relational measurements for cross-frame transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from collections import Counter, defaultdict
from random import Random

RULES = ('random','mass','sockets','last','index','joint')
ARMS = ('live','one')+RULES


def previous(row):
    base, own, up, down = row
    return base, own>>1, up>>1, tuple(x>>1 for x in down)


def proposals(rows, sizes, t):
    rng = Random(511000+t)
    orig = sorted({x[0] for x in rows})
    for rule in RULES:
        for turn in range(4):
            if rule=='random':
                yield [rng.randrange(2) for x in rows]
                continue
            if rule=='index':
                values = list(range(len(orig)))
                if turn:
                    rng.shuffle(values)
                table = dict(zip(orig,values))
                yield [(table[x[0]]>>t)&1 for x in rows]
                continue
            groups = defaultdict(list)
            for i,x in enumerate(rows):
                key = x[1]
                if rule=='last':
                    key = previous(x) if t else ()
                if rule=='joint':
                    key = x[1:3]
                mass = sizes[i]*(x[0][2] if rule=='sockets' else 1)
                groups[key].append((mass,i))
            bits = [0]*len(rows)
            for items in groups.values():
                if turn:
                    rng.shuffle(items)
                balance = 0
                for mass,i in sorted(items,key=lambda p:-p[0]):
                    bit = int(balance>0) if balance or not turn else rng.randrange(2)
                    bits[i] = bit
                    balance += -mass if bit else mass
            yield bits


def worlds(rows, sizes, t, count):
    # Build virtual vertices from the histogram. No real handles enter.
    classes = [i for i,n in enumerate(sizes) for _ in range(n)]
    slots, ends = defaultdict(list), defaultdict(list)
    for u,i in enumerate(classes):
        (kind,root,d),sent,received,kids = rows[i]
        if not root:
            ends[received,sent].append(u)
        for j,b in enumerate(kids):
            slots[sent,b].append((u,j))
    assert slots.keys()==ends.keys()
    rng = Random(512000+t)
    for _ in range(count):
        neighbors = [[-1]*(1+rows[i][0][2]) for i in classes]
        for key,places in slots.items():
            targets = ends[key][:]
            rng.shuffle(targets)
            for (u,j),v in zip(places,targets,strict=True):
                neighbors[u][j+1] = classes[v]
                neighbors[v][0] = classes[u]
        start = 0
        groups = []
        for n in sizes:
            if n>1:
                groups.append(neighbors[start:start+n])
            start += n
        yield groups


def score(groups, bits):
    # Existing singletons stay singleton, so only count gains inside ties.
    gains = pairs = 0
    for group in groups:
        hist = {}
        for ports in group:
            code = 0
            for i in ports:
                code = code*2+bits[i]
            old = hist.get(code,0)
            gains += (old==0)-(old==1)
            pairs += old
            hist[code] = old+1
    return gains, -pairs


def choose(counts, t, arm):
    rows = sorted(counts)
    sizes = [counts[k] for k in rows]
    batch = list(proposals(rows,sizes,t))
    if arm in RULES:
        index = 4*RULES.index(arm)
        stats = []
    else:
        stats = [[0,0] for _ in batch]
        for groups in worlds(rows,sizes,t,12 if arm=='live' else 1):
            for values,bits in zip(stats,batch):
                gain, neg = score(groups,bits)
                values[0] += gain
                values[1] += neg
        index = max(range(len(batch)),key=stats.__getitem__)
    table = batch[index]
    return dict(zip(rows,table)),dict(index=index,code=''.join(map(str,table)),stats=stats)


def operate(initial, send, arm):
    records = [(label,0,0,(0,)*label[2]) for label in initial]
    log = []
    for t in range(10):
        signals,program = choose(Counter(records),t,arm)
        emitted = [signals[r] for r in records]
        received = send(emitted)
        nxt = []
        for x,b,(parent,children) in zip(records,emitted,received,strict=True):
            base, sent, up, down = x
            nxt.append((base,2*sent+b,2*up+parent,
                        tuple(2*v+y for v,y in zip(down,children,strict=True))))
        log.append(dict(program=program,bits=''.join(map(str,emitted)),
                        inbox=''.join(str(p)+''.join(map(str,k)) for p,k in received)))
        records = nxt
    return log
