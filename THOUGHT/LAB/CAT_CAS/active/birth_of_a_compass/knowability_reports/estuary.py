"""Choose transient experiments and compile only the relations needed to exclude spurious histories.

FRAME: readout
OFF-FRAME: reconstructing past populations after an irreversible handoff
CARRIER: catalytic_tape
REPRO: python3 -B audit_estuary.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating and transferring relations between observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite populations of anonymous junctions, no hardware claim
"""
from collections import Counter
from functools import cache


def flags(word):
    while word:
        low = word&-word
        yield low.bit_length()-1
        word ^= low


def init(w):
    return sum(1<<(i|(i<<w)) for i in range(1<<w))


@cache
def fibers(w,s):
    # This cache is structural. It never sees a reading.
    index = list(flags(s))
    buckets = [0]*(1<<len(index))
    for x in range(1<<(2*w)):
        key = sum(((x>>j)&1)<<k for k,j in enumerate(index))
        buckets[key] |= 1<<x
    return tuple(buckets)


def abstract(w,relation,library,work,unary=False):
    wide = (1<<(1<<(2*w)))-1
    names = {tuple(p):i for i,p in enumerate(library)}
    bindings = []
    limit = 1 if unary else 2*w
    for s in sorted(range(1,1<<(2*w)),key=lambda k:(k.bit_count(),k)):
        if s.bit_count()>limit or wide==relation:
            break
        work['project'] += 1
        candidate = 0
        table = 0
        for i,cell in enumerate(fibers(w,s)):
            if cell&relation:
                candidate |= cell
                table |= 1<<i
        if wide&candidate==wide:
            continue
        wide &= candidate
        key = (s.bit_count(),table)
        if key not in names:
            names[key] = len(library)
            library.append(list(key))
            work['defined'] += 1
        else:
            work['reused'] += 1
        bindings.append([s,names[key]])
    assert relation and (wide==relation or unary)
    return bindings


def expand(w,library,bindings):
    r = (1<<(1<<(2*w)))-1
    for s,k in bindings:
        arity,t = library[k]
        f = fibers(w,s)
        assert arity==s.bit_count()
        r &= sum(f[i] for i in flags(t))
    return r


def move(w,r,pool,y):
    a,b = pool
    n = 1<<w
    copies = [0]*(w+1)
    for x in flags(r):
        copies[((x>>w)&a).bit_count()] |= 1<<(x&(n-1))
    out = 0
    for j in range(n):
        k = y-(j&b).bit_count()
        if 0<=k<=w:
            out |= copies[k]<<(j*n)
    return out


def resolve(w,initial):
    assert initial
    return [sorted({(x&s).bit_count() for x in flags(initial)})
            for s in range(1,1<<w)]


def answers(w,r,new):
    n = 1<<w
    return resolve(w,(r>>(new*n))&((1<<n)-1))


def preference(p):
    a,b = p
    return a.bit_count(),-b.bit_count(),-a,-b


def choose(w,r,menu,work):
    # Given the reference, the new contribution is a known translation
    # of the answer. Compute the scores once per old mask.
    n = 1<<w
    scores = {}
    for a,b in menu:
        if a in scores:
            continue
        groups = [0]*(w+1)
        sizes = [0]*(w+1)
        for x in flags(r):
            j = ((x>>w)&a).bit_count()
            groups[j] |= 1<<(x&(n-1))
            sizes[j] += 1
        scores[a] = n*sum(z*sum(len(vals)==1 for vals in resolve(w,g))
                          for z,g in zip(sizes,groups) if g)
    work['scored'] += len(menu)
    work['scores_computed'] += len(scores)
    return max(menu,key=lambda p:(scores[p[0]],*preference(p)))


class Compass:
    def __init__(self,library=None):
        self.library = [] if library is None else library
        self.cost = Counter()

    def encode(self,w,r):
        program = abstract(w,r,self.library,self.cost)
        return dict(library=self.library,program=program,width=w)

    def restore(self,packet):
        self.library = packet['library']
        return expand(packet['width'],self.library,packet['program'])

    def ask(self,w,r,menu):
        return choose(w,r,menu,self.cost)
