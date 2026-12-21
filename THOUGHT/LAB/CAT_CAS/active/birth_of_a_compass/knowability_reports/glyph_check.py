"""Private decoder driver and independent product audit.

FRAME: readout
OFF-FRAME: prediction on an opaque strict text decoding service
CARRIER: catalytic_tape
REPRO: python3 -B audit_glyph.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating reusable tests from paid corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model, no hardware claim
"""
from codecs import getincrementaldecoder
from collections import deque
from random import Random

LETTERS = bytes.fromhex('00 30 41 80 90 9f a0 c2 d8 dc df e0 ed f0 f4 ff')


def prepare():
    rng = Random(291221)
    names = ['ascii','utf-8','utf-16-le','shift_jis']*4
    rng.shuffle(names)
    def messages(source,n,a,b):
        return [bytes(source.choice(LETTERS) for _ in range(source.randint(a,b)))
                for _ in range(n)]
    return (dict(zip(LETTERS,names)),messages(rng,65536,1,9),
            messages(Random(291222),8192,10,24))


def accept(routes,w):
    if not w:
        return 0
    d = getincrementaldecoder(routes[w[0]])('strict')
    try:
        for x in w[1:]:
            d.decode(bytes([x]),False)
        d.decode(b'',True)
    except UnicodeDecodeError:
        return 0
    return 1


def reference(routes):
    # Empty, failed and live incremental decoder snapshots.
    def step(s,x):
        if s=='start':
            name = routes[x]
            return name,getincrementaldecoder(name)('strict').getstate()
        if s=='dead':
            return s
        name,snapshot = s
        d = getincrementaldecoder(name)('strict')
        d.setstate(snapshot)
        try:
            d.decode(bytes([x]),False)
        except UnicodeDecodeError:
            return 'dead'
        return name,d.getstate()

    def output(s):
        if s in ('start','dead'):
            return 0
        name,snapshot = s
        d = getincrementaldecoder(name)('strict')
        d.setstate(snapshot)
        try:
            d.decode(b'',True)
        except UnicodeDecodeError:
            return 0
        return 1

    states = ['start']
    ids = {'start':0}
    trans,labels = [],[]
    paths = [b'']
    for i,s in enumerate(states):
        assert len(states)<=10000
        row = []
        for x in LETTERS:
            nxt = step(s,x)
            if nxt not in ids:
                ids[nxt] = len(states)
                states.append(nxt)
                paths.append(paths[i]+bytes([x]))
            row.append(ids[nxt])
        trans.append(row)
        labels.append(output(s))
        assert labels[-1]==accept(routes,paths[i])
    # Quotient by equality of every future acceptance decision.
    colors = labels
    while True:
        new = []
        mapping = {}
        for label,row in zip(labels,trans):
            key = label,tuple(colors[q] for q in row)
            new.append(mapping.setdefault(key,len(mapping)))
        if new==colors:
            break
        colors = new
    reps = [colors.index(i) for i in range(len(mapping))]
    return len(states),dict(outputs=[labels[i] for i in reps],
                            transitions=[[colors[q] for q in trans[i]] for i in reps])


def apply(machine,w,start=0):
    for x in w:
        start = machine['transitions'][start][LETTERS.index(x)]
    return start


def answer(machine,w):
    return machine['outputs'][apply(machine,w)]


def product(truth,m):
    queue = deque([(0,0,b'')])
    seen = {(0,0)}
    first = None
    misses = 0
    while queue:
        a,b,w = queue.popleft()
        if truth['outputs'][a]!=m['outputs'][b]:
            misses += 1
            if first is None:
                first = w.hex()
        for x,i,j in zip(LETTERS,truth['transitions'][a],m['transitions'][b]):
            if (i,j) not in seen:
                seen.add((i,j))
                queue.append((i,j,w+bytes([x])))
        assert len(seen)<=500000
    return dict(pairs=len(seen),wrong=misses,first=first)


def ancestry(ref,events):
    # At each pair keep up to two distinct shortest separators.
    # To check universality over first steps, inspect every successor.
    trans,y = ref['transitions'],ref['outputs']
    shortest = {(i,j):[b''] for i,u in enumerate(y) for j,v in enumerate(y) if u!=v}
    while len(shortest)<len(y)*(len(y)-1):
        more = {}
        for i,row in enumerate(trans):
            for j,col in enumerate(trans):
                if i==j or (i,j) in shortest:
                    continue
                words = [bytes([c])+s for c,a,b in zip(LETTERS,row,col)
                         for s in shortest.get((a,b),())]
                if words:
                    more[i,j] = words[:2]
        assert more
        shortest.update(more)
    result = []
    for i,e in enumerate(events):
        a,b,s = [bytes.fromhex(e[name]) for name in ('old','new','test')]
        u,v = apply(ref,a),apply(ref,b)
        assert u!=v and [answer(ref,a+s),answer(ref,b+s)]==e['bits']
        assert len(set(e['bits']))==2
        d = len(shortest[u,v][0])
        assert len(s)>=d
        parent = e['parent']
        strict = False
        if parent is not None:
            tail = bytes.fromhex(events[parent]['test'])
            assert parent<i and s and s[1:]==tail
            options = [shortest[x,z] for x,z in zip(trans[u],trans[v])
                       if x!=z and len(shortest[x,z][0])==d-1]
            strict = d==len(s) and bool(options) and all(o==[tail] for o in options)
        depth = result[parent]['links']+1 if strict else 0
        result.append(dict(distance=d,strict=strict,links=depth))
    return result
