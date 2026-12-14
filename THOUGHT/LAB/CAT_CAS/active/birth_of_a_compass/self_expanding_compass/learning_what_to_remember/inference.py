"""Learn conditional implications between readings from repeated name patterns.

FRAME: bridge
CONSTRUCTION INPUTS: prior instructions, anonymized histories and paid binary feedback
VERIFICATION INPUTS: hidden partitions, unavailable labels and fresh menus after policy freeze
CARRIER: catalytic_tape
REPRO: python -B play.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to change which histories can share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous panels with binary calibration feedback
"""
from collections import Counter,deque
from functools import cache
from itertools import product
from random import Random

from evidence import check,ident


def shape(sites):
    labels = {}
    return tuple(labels.setdefault(x,len(labels)) for x in sites)


FORMS = sorted(set(shape(p) for p in product(range(4),repeat=4)))
check(len(FORMS)==15,'Unexpected exchange types')


def infer(episodes):
    book = [[0,0] for form in FORMS]
    counts = Counter()
    for history in episodes:
        for (x,y,z),(a,b,c) in product(history,repeat=2):
            j = FORMS.index(shape((x,y,a,b)))
            book[j][z] |= 1<<c
            counts[(j,z)] += 1
    check(all(all(row) for row in book),'Unobserved input type')
    return book,[counts[j,x] for j in range(15) for x in (0,1)]


def encode(book):
    word = sum(v<<(4*i+2*x) for i,row in enumerate(book) for x,v in enumerate(row))
    return list(word.to_bytes(8,'little'))


def decode(program):
    word = int.from_bytes(program[:8],'little')
    return [[word>>(4*i+2*x)&3 for x in (0,1)] for i in range(15)]


@cache
def consequences(raw,diagonal,value):
    book = decode(raw)
    return tuple((pat,book[i][value]-1) for i,pat in enumerate(FORMS)
                 if (pat[0]==pat[1])==diagonal and book[i][value] in (1,2))


def derive(raw,n,i,j,v):
    for shape4,bit in consequences(raw,i==j,v):
        known = (i,) if i==j else (i,j)
        fresh = max(shape4)+1-len(known)
        # Instantiate any free variables. Do not extrapolate unobserved laws.
        if not fresh:
            yield known[shape4[2]],known[shape4[3]],bit
        elif fresh==1:
            for k in range(n):
                if k not in known:
                    values = known+(k,)
                    yield values[shape4[2]],values[shape4[3]],bit
        else:
            for a,b in product(range(n),repeat=2):
                if a!=b and a not in known and b not in known:
                    values = known+(a,b)
                    yield values[shape4[2]],values[shape4[3]],bit


def survey(n,ask,cap,seed,program=None,method='learned'):
    # An empty program is an acquisition-only control. The explicit mirror
    # control is the familiar hand-written symmetry shortcut.
    values,paid,conflicts = {},[],[]
    raw = tuple(program[:8]) if program else ()
    ordering = program[8] if program else 0
    active = bool(program) or method=='mirror'
    edges = list(product(range(n),repeat=2))
    Random(seed+1111).shuffle(edges)
    if ordering:
        edges.sort(key=lambda ab:(int(ab[0]==ab[1]) if ordering==1 else
                                int(ab[0]!=ab[1]) if ordering==2 else ab[0]))
    costs = Counter()
    source = {}

    def propagate(new):
        queue = deque(new)
        while queue and active:
            i,j,x = queue.popleft()
            candidates = ((j,i,x),) if method=='mirror' else derive(raw,n,i,j,x)
            for a,b,v in candidates:
                costs['attempts'] += 1
                if (a,b) in values:
                    if values[a,b]!=v:
                        conflicts.append([i,j,x,a,b,v,values[a,b]])
                        return
                else:
                    values[a,b] = v
                    source[a,b] = (i,j)
                    queue.append((a,b,v))

    # Every arm pays for the same pilot. Its outcomes can falsify a transfer.
    pilot = list(product(range(min(n,4)),repeat=2))
    check(cap>=len(pilot),'Pilot outside budget')
    for i,j in pilot:
        z = ask(i,j)
        values[i,j] = z
        paid.append((i,j,z))
    propagate(paid)
    for i,j in edges:
        if active and conflicts:
            active = False
            values = {(a,b):v for a,b,v in paid}
            source.clear()
        if len(paid)==cap or len(values)==n*n:
            break
        if (i,j) not in values:
            z = ask(i,j)
            paid.append((i,j,z))
            values[i,j] = z
            propagate([(i,j,z)])
    if conflicts:
        values = {(a,b):v for a,b,v in paid}
        source.clear()
    positive,known,measured = [0]*n,[0]*n,[0]*n
    for (i,j),v in values.items():
        positive[i] |= v<<j
        known[i] |= 1<<j
    for i,j,_ in paid:
        measured[i] |= 1<<j
    check(sum(m.bit_count() for m in measured)==len(paid),'Duplicate charge')
    return dict(positive=positive,known=known,measured=measured,paid=len(paid),
                trace=ident(paid),derived=len(source),attempts=costs['attempts'],
                conflicts=conflicts,unseen=n*n-len(values))
